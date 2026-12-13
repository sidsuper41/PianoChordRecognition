import csv
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .common import CLASSES, choose_device, hardware_info, read_json, sha256, synchronize, write_json
from .data import ChordDataset, audit_dataset, image_tensor
from .metrics import classification_metrics, grouped_metrics, selective_metrics
from .models import load_checkpoint
from .train import predict_loader


def freeze_experiments(data_dir, runs_dir, path, allow_fixture=False):
    data_path, runs, path = Path(data_dir), Path(runs_dir), Path(path)
    if path.exists():
        raise FileExistsError("The choices are already frozen. Keep the existing file for final evaluation.")
    data_summary = audit_dataset(data_path, allow_fixture=allow_fixture)
    run_choices = {}
    settings = {}
    for name in ["baseline", "main", "no_augmentation"]:
        run = runs / name
        checkpoint_path = run / "best.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not checkpoint.get("training_complete"):
            raise ValueError(f"{name} is not a completed training run.")
        if checkpoint.get("pilot_only") or checkpoint["config"].get("pilot_only"):
            raise ValueError("A preliminary pilot checkpoint cannot be frozen as a final project model.")
        if checkpoint["manifest_sha256"] != data_summary["manifest_sha256"] or checkpoint["classes"] != CLASSES:
            raise ValueError("All runs must use this exact dataset and class order.")
        if checkpoint.get("synthetic_fixture") and not allow_fixture:
            raise ValueError("Fixture training is not final piano training.")
        validation = read_json(run / "validation.json")
        if validation["macro_f1"] != checkpoint["val_metrics"]["macro_f1"]:
            raise ValueError("Validation summary differs from its checkpoint.")
        settings[name] = checkpoint["config"]
        run_choices[name] = {
            "checkpoint": os.path.relpath(checkpoint_path.resolve(), path.parent.resolve()),
            "sha256": sha256(checkpoint_path), "config": checkpoint["config"],
            "val_accuracy": validation["accuracy"], "val_macro_f1": validation["macro_f1"],
            "threshold": checkpoint["validation_threshold"], "best_epoch": checkpoint["epoch"],
        }
    aug_config, plain_config = dict(settings["main"]), dict(settings["no_augmentation"])
    for config_copy in [aug_config, plain_config]:
        config_copy.pop("name", None)
        config_copy.pop("augmentation", None)
    if aug_config != plain_config or not settings["main"]["augmentation"] or settings["no_augmentation"]["augmentation"]:
        raise ValueError("The two ResNet runs must differ only in augmentation and their names.")
    if settings["baseline"]["model"] != "small_cnn" or settings["main"]["model"] != "resnet18":
        raise ValueError("Missing the proposed baseline or main architecture.")
    # Choose the demo model before looking at test performance.
    selected = max(run_choices, key=lambda name: (run_choices[name]["val_macro_f1"], run_choices[name]["val_accuracy"], name == "main"))
    frozen = {
        "schema_version": 1, "classes": CLASSES, "manifest_sha256": data_summary["manifest_sha256"],
        "created_utc": datetime.now(timezone.utc).isoformat(), "experiments": run_choices,
        "demo_model": selected, "selection_rule": "validation macro F1, then validation accuracy; prefer main on a tie",
        "synthetic_fixture": data_summary["synthetic_fixture"], "test_used_for_selection": False,
    }
    write_json(path, frozen)
    print(f"Frozen the three runs. Demo model selected using validation only: {selected}.")
    return frozen


def benchmark(net, row, data_dir, device, size, repeats=30):
    with Image.open(Path(data_dir) / row["path"]) as source:
        image = source.convert("RGB")
    times = []
    with torch.inference_mode():
        for _ in range(5):
            net(image_tensor(image, size).unsqueeze(0).to(device))
        synchronize(device)
        for _ in range(repeats):
            synchronize(device)
            start = time.perf_counter()
            tensor = image_tensor(image, size).unsqueeze(0).to(device)
            net(tensor).softmax(1).cpu().numpy()
            synchronize(device)
            times.append(1000*(time.perf_counter()-start))
    return {"median_ms": float(np.median(times)), "mean_ms": float(np.mean(times)),
            "p95_ms": float(np.percentile(times, 95)), "batch_size": 1, "repetitions": repeats,
            "includes": "image normalization, transfer, model, softmax, synchronization",
            "excludes": "camera capture and disk decoding; input is the prepared keyboard crop",
            "hardware": hardware_info(device)}


def evaluate_frozen(data_dir, freeze_path, output_dir, device_name="auto", allow_repeat=False, allow_fixture=False):
    data_path, freeze_path, save_dir = Path(data_dir), Path(freeze_path), Path(output_dir)
    frozen = read_json(freeze_path)
    data_summary = audit_dataset(data_path, allow_fixture=allow_fixture)
    if data_summary["manifest_sha256"] != frozen["manifest_sha256"]:
        raise ValueError("The dataset changed after choices were frozen.")
    if frozen.get("synthetic_fixture") and not allow_fixture:
        raise ValueError("A software fixture cannot produce the final project evaluation.")
    for run_info in frozen["experiments"].values():
        if sha256(freeze_path.parent / run_info["checkpoint"]) != run_info["sha256"]:
            raise ValueError("A checkpoint changed after choices were frozen.")
    log_path = data_path / "test_access_log.json"
    log = read_json(log_path) if log_path.exists() else []
    if log and not allow_repeat:
        raise ValueError("The test set has already been evaluated. Reuse saved results, or explicitly record a repeat with --allow-repeat.")
    if (save_dir / "results.json").exists():
        raise FileExistsError("Use a new output folder rather than overwriting a reported evaluation.")
    manifest = read_json(data_path / "manifest.json")
    test_rows = [r for r in manifest["records"] if r["split"] == "test"]
    if {r["label"] for r in test_rows} != set(range(6)):
        raise ValueError("The test split must include all six chords.")
    device = choose_device(device_name)
    torch.set_num_threads(4)
    event = {"started_utc": datetime.now(timezone.utc).isoformat(), "freeze_sha256": sha256(freeze_path),
             "manifest_sha256": frozen["manifest_sha256"], "status": "started"}
    log.append(event)
    write_json(log_path, log)
    save_dir.mkdir(parents=True, exist_ok=True)
    result = {"classes": CLASSES, "manifest_sha256": frozen["manifest_sha256"],
              "freeze_sha256": sha256(freeze_path), "test_evaluation_number": len(log),
              "synthetic_fixture": data_summary["synthetic_fixture"], "dataset": data_summary,
              "demo_model": frozen["demo_model"], "experiments": {}}
    for name, run_info in frozen["experiments"].items():
        net, checkpoint = load_checkpoint(freeze_path.parent / run_info["checkpoint"], device)
        config = checkpoint["config"]
        dataset = ChordDataset(data_path, test_rows, config["image_size"])
        loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, num_workers=0)
        labels, probs, loss = predict_loader(net, loader, device)
        metrics = classification_metrics(labels, probs.argmax(1))
        result["experiments"][name] = {
            **metrics, "loss": loss, "validation_accuracy": run_info["val_accuracy"],
            "validation_macro_f1": run_info["val_macro_f1"], "threshold": run_info["threshold"],
            "selective": selective_metrics(labels, probs, run_info["threshold"]["threshold"]),
            "grouped": grouped_metrics(test_rows, probs),
            "latency": benchmark(net, test_rows[0], data_path, device, config["image_size"]),
            "parameters": sum(p.numel() for p in net.parameters()),
        }
        with (save_dir / f"{name}_predictions.csv").open("w", newline="") as handle:
            fields = ["path", "session", "clip_id", "true", "predicted", "confidence", "accepted"] + CLASSES
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row, p in zip(test_rows, probs):
                writer.writerow({"path": row["path"], "session": row["session"], "clip_id": row["clip_id"],
                                 "true": row["chord"], "predicted": CLASSES[int(p.argmax())],
                                 "confidence": float(p.max()), "accepted": bool(p.max() >= run_info["threshold"]["threshold"]),
                                 **dict(zip(CLASSES, map(float, p)))})
        plot_confusion(metrics, save_dir / f"{name}_confusion.png", name)
        plot_examples(data_path, test_rows, probs, save_dir / f"{name}_examples.png", name)
        print(f"{name}: accuracy {metrics['accuracy']:.3f}; macro F1 {metrics['macro_f1']:.3f}")
        del net
    write_json(save_dir / "results.json", result)
    with (save_dir / "comparison.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "accuracy_all_images", "macro_f1_all_images", "coverage", "accepted_accuracy", "median_latency_ms"])
        for name, r in result["experiments"].items():
            writer.writerow([name, r["accuracy"], r["macro_f1"], r["selective"]["coverage"],
                             r["selective"]["accepted_accuracy"], r["latency"]["median_ms"]])
    plot_comparison(result, save_dir / "comparison.png")
    event["status"] = "completed"
    event["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(log_path, log)
    print(f"All test images were included in accuracy/F1. Results saved to {save_dir}.")
    return result


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_confusion(metrics, path, name):
    plt = _pyplot()
    matrix = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.8, 5.5))
    im = ax.imshow(matrix, cmap="Blues")
    labels = [c.replace("_", " ") for c in CLASSES]
    ax.set_xticks(range(6), labels, rotation=35, ha="right")
    ax.set_yticks(range(6), labels)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max()/2 else "black")
    ax.set_xlabel("Predicted chord")
    ax.set_ylabel("True chord")
    ax.set_title(name.replace("_", " "))
    fig.colorbar(im, ax=ax, fraction=.045)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_examples(data_path, rows, probs, path, name):
    plt = _pyplot()
    y = np.array([r["label"] for r in rows])
    prediction = probs.argmax(1)
    successes = []
    for c in range(6):
        indices = np.flatnonzero((y == c) & (prediction == y))
        if len(indices):
            successes.append(int(indices[0]))
    failures = list(np.flatnonzero(prediction != y))
    failures.sort(key=lambda i: -float(probs[i].max()))
    fig, axes = plt.subplots(2, 6, figsize=(15, 5.5))
    for row_axes, indices in zip(axes, [successes, failures[:6]]):
        for ax in row_axes:
            ax.axis("off")
        for ax, i in zip(row_axes, indices):
            with Image.open(data_path / rows[i]["path"]) as image:
                ax.imshow(image)
            ax.set_title(f"True: {CLASSES[y[i]].replace('_', ' ')}\n"
                         f"Pred: {CLASSES[prediction[i]].replace('_', ' ')} ({probs[i].max():.2f})", fontsize=8)
    if not failures:
        axes[1, 0].text(.1, .5, "No errors in this evaluation", transform=axes[1, 0].transAxes)
    fig.suptitle(f"{name}: first correct example per class; highest-confidence errors")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_comparison(result, path):
    plt = _pyplot()
    names = list(result["experiments"])
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(x-.18, [result["experiments"][n]["accuracy"] for n in names], .36, color="#003057", label="Accuracy")
    ax.bar(x+.18, [result["experiments"][n]["macro_f1"] for n in names], .36, color="#B3A369", label="Macro F1")
    ax.set_xticks(x, [n.replace("_", " ") for n in names])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score on all test images")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
