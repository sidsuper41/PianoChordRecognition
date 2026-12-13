import csv
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .common import CLASSES, NOTES, SEED, read_json, sha256, write_json


def session_name(session_num):
    return f"session_{int(session_num):02d}"


def make_plan(data_dir, seed=SEED):
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    plan_path = root / "capture_plan.csv"
    split_path = root / "splits.json"
    if plan_path.exists() or split_path.exists():
        raise FileExistsError("A capture plan already exists. Keep its session split fixed.")
    rng = np.random.default_rng(seed)
    order = rng.permutation(15) + 1
    split = {}
    for name, numbers in [("train", order[:9]), ("val", order[9:12]), ("test", order[12:])]:
        for session_num in numbers:
            split[session_name(session_num)] = name
    rows = []
    for session_num in range(1, 16):
        labels = np.repeat(np.arange(6), 2)
        while True:
            sequence = rng.permutation(labels)
            if np.all(sequence[:-1] != sequence[1:]):
                break
        takes = {name: 0 for name in CLASSES}
        for order_num, label in enumerate(sequence, 1):
            chord = CLASSES[int(label)]
            takes[chord] += 1
            rows.append({
                "session": session_name(session_num), "split": split[session_name(session_num)],
                "order": order_num, "chord": chord, "repeat": takes[chord],
                "notes": " ".join(NOTES[chord]),
                "filename": f"{order_num:02d}_{chord}_{takes[chord]}.mp4",
            })
    with plan_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(split_path, {"seed": seed, "sessions": split})
    (root / "clips").mkdir(exist_ok=True)
    print(f"Created {plan_path}: 15 sessions, 12 clips per session, 180 clips total.")
    return rows


def session_plan(data_dir, session_num):
    with (Path(data_dir) / "capture_plan.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    name = session_name(session_num)
    session_rows = [r for r in rows if r["session"] == name]
    if len(session_rows) != 12:
        raise ValueError(f"The plan must contain 12 entries for {name}.")
    return session_rows


def save_session(data_dir, session_num, lighting, position, notes, roi):
    name = session_name(session_num)
    path = Path(data_dir) / "sessions" / f"{name}.json"
    if path.exists():
        session_info = read_json(path)
    else:
        session_info = {"session": name, "source": "self-recorded", "clips": {}}
    session_info.update({"lighting": lighting, "camera_position": position, "notes": notes, "roi": list(roi)})
    session_info["recorded_or_imported_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(path, session_info)
    return path


def select_roi(frame):
    x, y, w, h = cv2.selectROI("Select keyboard and whole hand, then press ENTER", frame, False, False)
    cv2.destroyAllWindows()
    if min(w, h) <= 0:
        raise ValueError("ROI selection cancelled.")
    height, width = frame.shape[:2]
    return [x / width, y / height, (x + w) / width, (y + h) / height]


def capture_session(data_dir, session_num, camera=0, seconds=6, lighting="", position="", notes=""):
    plan = session_plan(data_dir, session_num)
    cap = cv2.VideoCapture(int(camera))
    if not cap.isOpened():
        raise RuntimeError("Could not open the camera. Close other camera apps or use phone import.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    folder = Path(data_dir) / "clips" / session_name(session_num)
    folder.mkdir(parents=True, exist_ok=True)
    writer = None
    try:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Camera opened but did not supply an image.")
        prior_metadata = Path(data_dir) / "sessions" / f"{session_name(session_num)}.json"
        if prior_metadata.exists() and any(folder.glob("*.mp4")):
            roi = read_json(prior_metadata)["roi"]
            print("Resuming this session with its original crop. Keep the original camera position.")
        else:
            roi = select_roi(frame)
        metadata_path = save_session(data_dir, session_num, lighting, position, notes, roi)
        for entry in plan:
            path = folder / entry["filename"]
            if path.exists():
                continue
            print(f"{entry['order']}/12: {entry['chord']} ({entry['notes']}). Lift and replace your hand. R records; Q stops.")
            writer = None
            started = None
            count = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Camera frame was lost.")

                # Save the camera frame before adding the chord prompt.
                if writer is not None:
                    writer.write(frame)
                    count += 1
                preview = frame.copy()
                elapsed = 0 if started is None else time.perf_counter() - started
                text = f"{entry['order']}/12 {entry['chord']}  {'RECORDING' if writer else 'R: record'} {elapsed:.1f}/{seconds}s"
                cv2.putText(preview, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, .75, (0, 255, 0), 2)
                cv2.imshow("Piano capture - Q quits", preview)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    if writer is not None:
                        writer.release()
                        path.unlink(missing_ok=True)
                    return
                if key == ord("r") and writer is None:
                    h, w = frame.shape[:2]
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    fps = fps if 5 <= fps <= 120 else 30.0
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    if not writer.isOpened():
                        raise RuntimeError("Could not create the video file.")
                    started = time.perf_counter()
                if writer is not None and elapsed >= seconds:
                    writer.release()
                    writer = None
                    session_info = read_json(metadata_path)
                    session_info["clips"][path.name] = {"frames": count, "elapsed_seconds": elapsed}
                    write_json(metadata_path, session_info)
                    break
    finally:
        if writer is not None:
            writer.release()
            path.unlink(missing_ok=True)
        cap.release()
        cv2.destroyAllWindows()


def phone_mapping(videos, plan):

    aliases = {"cm": "C_major", "fm": "F_major", "gm": "G_major",
               "am": "A_minor", "dm": "D_minor", "em": "E_minor"}
    named_clips = {}
    for path in videos:
        match = re.fullmatch(r"(CM|FM|GM|Am|Dm|Em)take([12])", path.stem, flags=re.IGNORECASE)
        if match:
            clip_key = (aliases[match[1].lower()], int(match[2]))
            if clip_key in named_clips:
                raise ValueError(f"Duplicate named chord/take: {clip_key}.")
            named_clips[clip_key] = path
    if named_clips:
        expected_clips = {(row["chord"], int(row["repeat"])) for row in plan}
        if len(named_clips) != len(videos) or set(named_clips) != expected_clips:
            raise ValueError("Named clips must include exactly take 1 and take 2 of every chord; do not mix naming styles.")
        return [(named_clips[(row["chord"], int(row["repeat"]))], row) for row in plan]
    return list(zip(sorted(videos), plan))


def import_phone(data_dir, session_num, source_dir, lighting="", position="", notes="", roi=None, confirm=True):
    source_path = Path(source_dir)
    plan = session_plan(data_dir, session_num)
    videos = sorted(p for p in source_path.iterdir() if p.suffix.lower() in {".mp4", ".mov", ".m4v"})
    if len(videos) != 12:
        raise ValueError("Put exactly the 12 session clips in the import folder, in capture order.")
    folder = Path(data_dir) / "clips" / session_name(session_num)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("This session already contains recordings. Its videos and crop were not changed.")
    mapping = phone_mapping(videos, plan)
    print("Import mapping (named chord/take labels, or recording order for original camera filenames):")
    for p, entry in mapping:
        print(f"  {p.name} -> {entry['chord']} ({entry['notes']})")
    if confirm and input("Have you checked this mapping against your recordings? Type yes: ").strip().lower() != "yes":
        return
    cap = cv2.VideoCapture(str(mapping[0][0]))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError("Could not read the first recording.")
    roi = select_roi(frame) if roi is None else roi
    metadata_path = save_session(data_dir, session_num, lighting, position, notes, roi)
    session_info = read_json(metadata_path)
    folder.mkdir(parents=True, exist_ok=True)
    for src_path, entry in mapping:

        name = Path(entry["filename"]).with_suffix(src_path.suffix.lower()).name
        dest_path = folder / name
        if dest_path.exists():
            raise FileExistsError(dest_path)
        shutil.copy2(src_path, dest_path)
        session_info["clips"][name] = {"original_filename": src_path.name, "source_sha256": sha256(src_path)}
    write_json(metadata_path, session_info)
    print(f"Imported 12 videos into {folder}.")
