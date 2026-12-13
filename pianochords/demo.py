import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .capture import select_roi
from .common import CLASSES, choose_device, read_json, sha256, synchronize, write_json
from .data import image_tensor
from .models import load_checkpoint


def frozen_checkpoint(freeze_path):
    freeze_path = Path(freeze_path)
    choices = read_json(freeze_path)
    run_info = choices["experiments"][choices["demo_model"]]
    path = freeze_path.parent / run_info["checkpoint"]
    if sha256(path) != run_info["sha256"]:
        raise ValueError("The selected checkpoint changed after freezing.")
    return path


class Predictor:
    def __init__(self, checkpoint_path, device_name="auto", roi=None, allow_fixture=False, allow_pilot=False):
        self.device = choose_device(device_name)
        torch.set_num_threads(4)
        self.model, self.checkpoint = load_checkpoint(checkpoint_path, self.device)
        if not self.checkpoint.get("training_complete"):
            raise ValueError("This checkpoint is not a completed training run.")
        if self.checkpoint.get("synthetic_fixture") and not allow_fixture:
            raise ValueError("A software-test checkpoint must not be used as a trained piano recognizer.")
        if self.checkpoint.get("pilot_only") and not allow_pilot:
            raise ValueError("This is a preliminary pilot model; use --allow-pilot only for a diagnostic demo.")
        self.roi = roi
        self.size = self.checkpoint["config"]["image_size"]
        self.threshold = self.checkpoint["validation_threshold"]["threshold"]
        self.threshold_status = self.checkpoint["validation_threshold"].get("status", "validation_target_met")

    def predict(self, rgb):
        synchronize(self.device)
        start = time.perf_counter()
        x = image_tensor(rgb, self.size, roi=self.roi).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probs = self.model(x).softmax(1)[0].cpu().numpy()
        synchronize(self.device)
        label_id = int(probs.argmax())
        confidence = float(probs[label_id])
        return {
            "predicted": CLASSES[label_id], "confidence": confidence,
            "accepted": confidence >= self.threshold, "threshold": self.threshold,
            "threshold_status": self.threshold_status,
            "probabilities": dict(zip(CLASSES, map(float, probs))),
            "processing_ms": 1000*(time.perf_counter()-start),
        }


def predict_image(checkpoint, path, output=None, device_name="auto", roi=None, allow_pilot=False):
    predictor = Predictor(checkpoint, device_name, roi, allow_pilot=allow_pilot)
    with Image.open(path) as image:
        result = predictor.predict(image.convert("RGB"))
    if output:
        write_json(output, result)
    return result


def draw_feedback(frame, result, target, roi=None):
    frame = frame.copy()
    h, w = frame.shape[:2]
    panel = np.full((h, 370, 3), 245, np.uint8)
    if roi is not None:
        x0, y0, x1, y1 = roi
        cv2.rectangle(frame, (round(x0*w), round(y0*h)), (round(x1*w), round(y1*h)), (180, 163, 70), 2)
    def text(line, y, color=(45, 45, 45), size=.65):
        cv2.putText(panel, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, cv2.LINE_AA)
    text("Piano chord practice", 35, size=.8)
    text("Target: " + target.replace("_", " "), 75)
    if result["accepted"]:
        text("Shape: " + result["predicted"].replace("_", " "), 112)
        match = result["predicted"] == target
        text("MATCH" if match else "Different chord shape", 147, (50, 130, 50) if match else (45, 45, 180))
    else:
        if result.get("threshold_status") == "validation_target_not_met":
            text("Not ready for reliable feedback", 112, (30, 120, 170), size=.55)
        else:
            text("Uncertain - check camera view", 112, (30, 120, 170), size=.58)
        text("Best guess: " + result["predicted"].replace("_", " "), 147, size=.55)
    text(f"Model score: {result['confidence']:.2f}", 182, size=.58)
    text(f"Processing: {result['processing_ms']:.0f} ms", 212, size=.58)
    for i, name in enumerate(CLASSES):
        y = 250+i*42
        if y+30 > h-80:
            break
        text(f"{i+1}: {name.replace('_', ' ')}", y, size=.52)
        prob = result["probabilities"][name]
        cv2.rectangle(panel, (14, y+8), (14+round(310*prob), y+18), (87, 48, 0), -1)
    text("1-6: target   Q: quit", h-55, size=.48)
    text("Visible shape only; no sound check", h-25, size=.43)
    return np.hstack([frame, panel])


def run_demo(checkpoint, camera=0, video=None, output=None, target="C_major", roi_path=None,
             device_name="auto", headless=False, allow_fixture=False, allow_pilot=False):
    if target not in CLASSES:
        raise ValueError("Unknown target chord.")
    if headless and video is None:
        raise ValueError("Headless mode requires a prerecorded video.")
    if headless and roi_path is None:
        raise ValueError("Headless mode requires a saved ROI JSON file.")
    cap = cv2.VideoCapture(str(video) if video is not None else int(camera))
    if not cap.isOpened():
        raise RuntimeError("Could not open the requested camera or video.")
    writer = None
    times = []
    num_frames = 0
    try:
        ok, frame = cap.read()
        if not ok:
            raise ValueError("The video contains no readable frames.")
        if roi_path is None:
            roi = select_roi(frame)
        else:
            roi_data = read_json(roi_path)
            roi = roi_data["roi"] if isinstance(roi_data, dict) else roi_data
        predictor = Predictor(checkpoint, device_name, roi, allow_fixture, allow_pilot)
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 120 else 30.0
        while ok:

            scale = min(720/frame.shape[0], 1550/frame.shape[1])
            display = cv2.resize(frame, (max(2, int(frame.shape[1]*scale)//2*2),
                                         max(2, int(frame.shape[0]*scale)//2*2)))
            result = predictor.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            times.append(result["processing_ms"])
            preview = draw_feedback(display, result, target, roi)
            if predictor.checkpoint.get("pilot_only"):
                cv2.putText(preview, "PRELIMINARY PILOT", (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            .8, (0, 0, 220), 2, cv2.LINE_AA)
            if output:
                if writer is None:
                    Path(output).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                             (preview.shape[1], preview.shape[0]))
                    if not writer.isOpened():
                        raise RuntimeError("Could not create the demo output video.")
                writer.write(preview)
            num_frames += 1
            if not headless:
                cv2.imshow("Piano chord practice", preview)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if ord("1") <= key <= ord("6"):
                    target = CLASSES[key-ord("1")]
            ok, frame = cap.read()
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not headless:
            cv2.destroyAllWindows()
    summary = {"frames": num_frames, "processing_median_ms": float(np.median(times)),
               "processing_p95_ms": float(np.percentile(times, 95)),
               "video_playback_fps": fps,
               "note": "A rendered video uses its source playback rate; this does not imply live processing at that rate."}
    if output:
        write_json(Path(output).with_suffix(".json"), summary)
    return summary
