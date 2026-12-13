import hashlib
import json
import os
import platform
import random
from pathlib import Path

import numpy as np

CLASSES = ["C_major", "F_major", "G_major", "A_minor", "D_minor", "E_minor"]
NOTES = {
    "C_major": ["C4", "E4", "G4"],
    "F_major": ["F4", "A4", "C5"],
    "G_major": ["G4", "B4", "D5"],
    "A_minor": ["A4", "C5", "E5"],
    "D_minor": ["D4", "F4", "A4"],
    "E_minor": ["E4", "G4", "B4"],
}
SEED = 4580
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
PRETRAINED_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp_path.replace(path)


def sha256(path):
    file_hash = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            file_hash.update(chunk)
    return file_hash.hexdigest()


def set_seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def choose_device(device_name="auto"):
    import torch

    if device_name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable.")
    return device


def synchronize(device):
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def hardware_info(device):
    import torch

    details = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "torch_threads": torch.get_num_threads(),
    }
    if device.type == "cuda":
        details["gpu"] = torch.cuda.get_device_name(device)
    return details
