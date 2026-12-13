import csv
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance

from .common import CLASSES, MEAN, STD, read_json, sha256, write_json


def keyboard_image(img, roi=None, size=224):

    if not isinstance(img, Image.Image):
        img = Image.fromarray(np.asarray(img, dtype=np.uint8))
    img = img.convert("RGB")
    if roi is not None:
        x0, y0, x1, y1 = map(float, roi)
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("ROI must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1.")
        w, h = img.size
        box = (int(x0*w), int(y0*h), int(x1*w), int(y1*h))
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("The ROI is smaller than one pixel.")
        img = img.crop(box)
    w, h = img.size
    scale = size / max(w, h)
    resized = img.resize((max(1, round(w*scale)), max(1, round(h*scale))), Image.Resampling.BILINEAR)
    padded = Image.new("RGB", (size, size), tuple(round(255*v) for v in MEAN))
    padded.paste(resized, ((size-resized.width)//2, (size-resized.height)//2))
    return padded


def image_tensor(img, size=224, augment=False, rng=None, rotation=5.0, brightness=0.2, roi=None):
    import torch

    img = keyboard_image(img, roi, size)
    if augment:
        if rng is None:
            raise ValueError("An explicit augmentation RNG is required.")
        angle = float(rng.uniform(-rotation, rotation))
        img = img.rotate(angle, Image.Resampling.BILINEAR,
                             fillcolor=tuple(round(255*v) for v in MEAN))
        img = ImageEnhance.Brightness(img).enhance(float(rng.uniform(1-brightness, 1+brightness)))
    pixels = np.asarray(img, dtype=np.float32)/255.0
    pixels = (pixels - np.array(MEAN, np.float32))/np.array(STD, np.float32)
    return torch.from_numpy(pixels.transpose(2, 0, 1).copy())


class ChordDataset:
    def __init__(self, data_dir, rows, size=224, augment=False, seed=4580,
                 rotation=5.0, brightness=0.2):
        self.root = Path(data_dir)
        self.records = rows
        self.size = size
        self.augment = augment
        self.seed = seed
        self.epoch = 0
        self.rotation = rotation
        self.brightness = brightness

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]

        # Augmentation has its own RNG so batch order stays fixed in the ablation.
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        with Image.open(self.root / row["path"]) as img:
            tensor = image_tensor(img, self.size, self.augment, rng, self.rotation, self.brightness)
        return tensor, int(row["label"]), index


def _clip_frames(path, count, trim_start=1.0, trim_end=0.5):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {path}.")
    try:
        num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0 or num_frames <= 0:
            raise ValueError(f"Missing frame count or frame rate: {path}.")
        start, end = round(trim_start*fps), num_frames-1-round(trim_end*fps)
        frame_ids = np.rint(np.linspace(start, end, count)).astype(int)
        if start < 0 or end >= num_frames or end < start or len(np.unique(frame_ids)) != count:
            raise ValueError(f"{path.name} is too short for {count} spaced frames after trimming.")

        selected_frames = set(map(int, frame_ids))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for frame_id in range(start, end+1):
            if not cap.grab():
                raise ValueError(f"Could not decode frame {frame_id} of {path}.")
            if frame_id in selected_frames:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Could not retrieve frame {frame_id} of {path}.")
                yield frame_id, frame_id/fps, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def prepare_dataset(data_dir, count=10, size=224, allow_partial=False):
    root = Path(data_dir)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError("manifest.json already exists. Use a new dataset folder for a new extraction.")
    split_spec = read_json(root / "splits.json")
    with (root / "capture_plan.csv").open() as handle:
        plan = list(csv.DictReader(handle))
    rows = []
    missing = []
    for entry in plan:
        session = entry["session"]
        stem = Path(entry["filename"]).stem
        candidates = [p for p in (root / "clips" / session).glob(stem + ".*")
                      if p.suffix.lower() in {".mp4", ".mov", ".m4v"}]
        if len(candidates) == 0:
            missing.append(f"{session}/{entry['filename']}")
            continue
        if len(candidates) != 1:
            raise ValueError(f"Multiple recordings have the same clip ID: {session}/{stem}.")
        clip = candidates[0]
        session_info = read_json(root / "sessions" / f"{session}.json")
        roi = session_info.get("roi")
        if roi is None:
            raise ValueError(f"Missing keyboard crop for {session}.")
        clip_id = f"{session}/{stem}"
        clip_hash = sha256(clip)
        original_hash = session_info.get("clips", {}).get(clip.name, {}).get("source_sha256")
        if original_hash is not None and original_hash != clip_hash:
            raise ValueError(f"The raw recording changed after import: {clip}.")
        for frame_num, (frame_index, time_seconds, rgb) in enumerate(_clip_frames(clip, count)):
            img = keyboard_image(rgb, roi, size)
            path = Path("images") / session / entry["chord"] / f"{stem}_frame_{frame_num:02d}.png"
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            img.save(root / path)
            gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
            rows.append({
                "path": path.as_posix(), "session": session,
                "split": split_spec["sessions"][session],
                "chord": entry["chord"], "label": CLASSES.index(entry["chord"]),
                "clip_id": clip_id, "source_clip": clip.relative_to(root).as_posix(),
                "source_sha256": clip_hash,
                "source_frame": frame_index, "source_time_seconds": time_seconds,
                "source_width": int(rgb.shape[1]), "source_height": int(rgb.shape[0]),
                "sha256": sha256(root / path),
                "mean_brightness": float(gray.mean()),
                "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            })
    if missing and not allow_partial:
        raise ValueError(f"{len(missing)} clips are missing. First missing clips: {missing[:5]}. "
                         "Finish capture, or use --allow-partial for pilot inspection only.")
    if not rows:
        raise ValueError("No images were extracted.")
    index_data = {
        "schema_version": 2, "classes": CLASSES, "seed": split_spec["seed"],
        "source": "self-recorded", "synthetic_fixture": False,
        "partial": bool(missing), "frames_per_clip": count, "image_size": size,
        "preprocessing": {"crop": "per-session normalized ROI", "resize": "aspect-preserving letterbox",
                          "normalization_mean": MEAN, "normalization_std": STD,
                          "trim_start_seconds": 1.0, "trim_end_seconds": 0.5},
        "records": rows,
    }
    write_json(manifest_path, index_data)
    try:
        summary = audit_dataset(root, require_complete=not allow_partial)
    except Exception:

        manifest_path.unlink(missing_ok=True)
        raise
    write_json(root / "dataset_summary.json", summary)
    print(f"Extracted {len(rows)} images. Manifest: {manifest_path}")
    return summary


def audit_dataset(data_dir, require_complete=True, allow_fixture=False):
    root = Path(data_dir)
    index_data = read_json(root / "manifest.json")
    if index_data["classes"] != CLASSES:
        raise ValueError("Class order does not match the project's six chords.")
    if index_data.get("synthetic_fixture") and not allow_fixture:
        raise ValueError("Synthetic fixtures are for software tests, not project training or reported evaluation.")
    if require_complete and index_data.get("partial"):
        raise ValueError("A partial pilot dataset cannot be used as the full experiment.")
    # Keep every frame from a recording session in the same split.
    sessions = defaultdict(set)
    hashes = defaultdict(set)
    source_hashes = defaultdict(set)
    clips = defaultdict(list)
    counts = Counter()
    paths = set()
    for row in index_data["records"]:
        if row["split"] not in {"train", "val", "test"}:
            raise ValueError("Unknown split.")
        if row["path"] in paths:
            raise ValueError(f"Repeated image path: {row['path']}.")
        paths.add(row["path"])
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"Missing or invalid image path: {row['path']}.")
        if sha256(path) != row["sha256"]:
            raise ValueError(f"An image changed after extraction: {row['path']}.")
        if row["chord"] != CLASSES[int(row["label"])]:
            raise ValueError("A chord name and numeric label disagree.")
        sessions[row["session"]].add(row["split"])
        hashes[row["sha256"]].add(row["split"])
        if row.get("source_sha256"):
            source_hashes[row["source_sha256"]].add(row["split"])
        clips[row["clip_id"]].append(row)
        counts[(row["split"], row["chord"])] += 1
    if any(len(v) != 1 for v in sessions.values()):
        raise ValueError("Session leakage: a session occurs in multiple splits.")
    if any(len(v) > 1 for v in hashes.values()):
        raise ValueError("Exact duplicate images cross split boundaries.")
    if any(len(v) > 1 for v in source_hashes.values()):
        raise ValueError("An identical source video crosses split boundaries, even if its crops differ.")
    for clip, rows in clips.items():
        if len({(r['session'], r['split'], r['chord']) for r in rows}) != 1:
            raise ValueError(f"A clip has inconsistent labels or split assignments: {clip}.")
    split_sessions = {split: sorted(k for k, v in sessions.items() if split in v)
                      for split in ["train", "val", "test"]}
    planned = read_json(root / "splits.json")["sessions"]
    if any(session not in planned or values != {planned[session]} for session, values in sessions.items()):
        raise ValueError("Manifest split assignments differ from the fixed capture plan.")
    if require_complete:
        if [len(split_sessions[s]) for s in ["train", "val", "test"]] != [9, 3, 3]:
            raise ValueError("The proposal requires 9 train, 3 validation, and 3 test sessions.")
        for session in sessions:
            session_clips = [rows for rows in clips.values() if rows[0]["session"] == session]
            class_counts = Counter(rows[0]["chord"] for rows in session_clips)
            if any(class_counts[chord] != 2 for chord in CLASSES):
                raise ValueError(f"{session} needs two clips of every chord.")
        if any(len(rows) != index_data["frames_per_clip"] for rows in clips.values()):
            raise ValueError("Not every clip has the specified frame count.")
    return {
        "source": index_data["source"], "synthetic_fixture": index_data.get("synthetic_fixture", False),
        "images": len(paths), "clips": len(clips), "sessions": len(sessions),
        "split_sessions": split_sessions,
        "class_counts": {split: {c: counts[(split, c)] for c in CLASSES}
                         for split in ["train", "val", "test"]},
        "manifest_sha256": sha256(root / "manifest.json"),
        "exact_duplicate_groups_within_splits": sum(v > 1 for v in Counter(r["sha256"] for r in index_data["records"]).values()),
    }


def contact_sheets(data_dir, output_dir):

    from PIL import ImageDraw

    root, output = Path(data_dir), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    index_data = read_json(root / "manifest.json")
    for session in sorted({r["session"] for r in index_data["records"]}):
        clip_rows = {}
        for row in index_data["records"]:
            if row["session"] == session:
                clip_rows.setdefault(row["clip_id"], row)
        sheet = Image.new("RGB", (960, 800), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((15, 10), f"{session}: check notes, labels, full hand, crop, and focus", fill="black")
        for i, row in enumerate(clip_rows.values()):
            x, y = (i % 4)*240, 45+(i // 4)*245
            with Image.open(root / row["path"]) as img:
                img = img.convert("RGB")
                img.thumbnail((224, 210))
                sheet.paste(img, (x+8, y))
            draw.text((x+8, y+212), row["chord"].replace("_", " "), fill="black")
            draw.text((x+8, y+227), Path(row["clip_id"]).name, fill="black")
        sheet.save(output / f"{session}.png")
    print(f"Saved label-review sheets to {output}. These annotated sheets are not training inputs.")
