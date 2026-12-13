import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .common import CLASSES, choose_device, hardware_info, read_json, set_seed, sha256, write_json
from .data import ChordDataset, audit_dataset
from .metrics import classification_metrics, select_threshold
from .models import load_checkpoint, make_model


def predict_loader(net, loader, device):
    net.eval()
    prob_batches, label_batches = [], []
    total_loss = 0.0
    with torch.inference_mode():
        for imgs, y_batch, _ in loader:
            imgs, y_batch = imgs.to(device), y_batch.to(device)
            logits = net(imgs)
            total_loss += float(nn.functional.cross_entropy(logits, y_batch, reduction="sum").item())
            prob_batches.append(logits.softmax(1).cpu().numpy())
            label_batches.append(y_batch.cpu().numpy())
    y_true = np.concatenate(label_batches)
    probs = np.concatenate(prob_batches)
    return y_true, probs, total_loss/len(y_true)


def _training_mode(net, phase, config):
    if phase == "head":
        net.eval()
        net.fc.train()
    else:
        net.train()
        # Keep the pretrained BatchNorm statistics during fine-tuning.
        if config["model"] == "resnet18" and config.get("freeze_batchnorm", True):
            for layer in net.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()


def _save_checkpoint(path, net, config, epoch, val_metrics, data_hash, initial_weights_hash, complete=False):
    torch.save({
        "state_dict": {name: weight.detach().cpu() for name, weight in net.state_dict().items()},
        "model_type": config["model"], "classes": CLASSES, "config": config,
        "epoch": epoch, "val_metrics": val_metrics, "manifest_sha256": data_hash,
        "pretrained_sha256": initial_weights_hash, "training_complete": complete,
    }, path)


def train_model(data_dir, config_path, run_dir, pretrained_path=None, device_name="auto", allow_fixture=False,
                pilot=False):
    config = read_json(config_path)
    config.setdefault("seed", 4580)
    config.setdefault("image_size", 224)
    config.setdefault("batch_size", 32)
    config.setdefault("rotation_degrees", 5.0)
    config.setdefault("brightness_change", 0.2)
    root, run = Path(data_dir), Path(run_dir)
    if run.exists() and any(run.iterdir()):
        raise FileExistsError("Use an empty run directory so an earlier experiment is not overwritten.")
    summary = audit_dataset(root, require_complete=not pilot, allow_fixture=allow_fixture)
    manifest = read_json(root / "manifest.json")
    if pilot:
        config["pilot_only"] = True
        print("PRELIMINARY PILOT: incomplete real dataset; not a final project model or test result.", flush=True)
    if not manifest.get("synthetic_fixture") and (manifest["frames_per_clip"] != 10 or manifest["image_size"] != 224):
        raise ValueError("The proposed real experiment uses 10 frames per clip and 224-pixel inputs.")
    train_rows = [row for row in manifest["records"] if row["split"] == "train"]
    val_rows = [row for row in manifest["records"] if row["split"] == "val"]
    for rows in [train_rows, val_rows]:
        if {r["label"] for r in rows} != set(range(6)):
            raise ValueError("Training and validation must each contain all six classes.")
    set_seed(config["seed"])
    torch.set_num_threads(config.get("cpu_threads", 4))
    device = choose_device(device_name)
    if config["model"] == "resnet18" and pretrained_path is None:
        raise ValueError("The main model must start with the official pretrained ResNet18 backbone.")
    net = make_model(config["model"], pretrained_path if config["model"] == "resnet18" else None).to(device)
    train_set = ChordDataset(root, train_rows, config["image_size"], config["augmentation"], config["seed"],
                             config["rotation_degrees"], config["brightness_change"])
    val_set = ChordDataset(root, val_rows, config["image_size"])
    shuffle_rng = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(train_set, batch_size=config["batch_size"], shuffle=True,
                              num_workers=0, generator=shuffle_rng)
    val_loader = DataLoader(val_set, batch_size=config["batch_size"], shuffle=False, num_workers=0)
    run.mkdir(parents=True, exist_ok=True)
    write_json(run / "config.json", config)
    write_json(run / "hardware.json", hardware_info(device))
    initial_weights_hash = sha256(pretrained_path) if config["model"] == "resnet18" else None
    data_hash = summary["manifest_sha256"]
    phases = [("scratch", config["epochs"], config["learning_rate"])] if config["model"] == "small_cnn" else [
        ("head", config["head_epochs"], config["head_learning_rate"]),
        ("finetune", config["finetune_epochs"], config["finetune_learning_rate"]),
    ]
    if sum(count for _, count, _ in phases) <= 0:
        raise ValueError("At least one training epoch is required.")
    # Select checkpoints on validation macro F1, then accuracy and loss.
    best_score = None
    hist = []
    epoch = 0
    for phase, epochs, lr in phases:
        if epochs <= 0:
            continue
        for param in net.parameters():
            param.requires_grad = phase != "head"
        if phase == "head":
            for param in net.fc.parameters():
                param.requires_grad = True
        opt = torch.optim.SGD([weight for weight in net.parameters() if weight.requires_grad], lr=lr,
                                    momentum=config.get("momentum", 0.9), weight_decay=config.get("weight_decay", 1e-4))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        for _ in range(epochs):
            train_set.epoch = epoch
            _training_mode(net, phase, config)
            total_loss, correct, num_images = 0.0, 0, 0
            for imgs, y_batch, _ in train_loader:
                imgs, y_batch = imgs.to(device), y_batch.to(device)
                opt.zero_grad(set_to_none=True)
                logits = net(imgs)
                loss = nn.functional.cross_entropy(logits, y_batch)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss. Stop and inspect the inputs and learning rate.")
                loss.backward()
                opt.step()
                total_loss += float(loss.item())*len(y_batch)
                correct += int((logits.detach().argmax(1) == y_batch).sum().item())
                num_images += len(y_batch)
            yv, pv, val_loss = predict_loader(net, val_loader, device)
            metrics = classification_metrics(yv, pv.argmax(1))
            epoch += 1
            row = {"epoch": epoch, "phase": phase, "learning_rate": opt.param_groups[0]["lr"],
                   "train_loss": total_loss/num_images, "train_accuracy": correct/num_images,
                   "val_loss": val_loss, "val_accuracy": metrics["accuracy"], "val_macro_f1": metrics["macro_f1"]}
            hist.append(row)
            score = (metrics["macro_f1"], metrics["accuracy"], -val_loss)
            if best_score is None or score > best_score:
                best_score = score
                _save_checkpoint(run / "best.pt", net, config, epoch, metrics, data_hash, initial_weights_hash)
            scheduler.step()
            print(f"epoch {epoch:02d} {phase:8s}  loss {row['train_loss']:.4f}  "
                  f"train {row['train_accuracy']:.3f}  val {metrics['accuracy']:.3f}  F1 {metrics['macro_f1']:.3f}", flush=True)
    best_net, checkpoint = load_checkpoint(run / "best.pt", device)
    yv, pv, val_loss = predict_loader(best_net, val_loader, device)
    threshold = select_threshold(yv, pv, config.get("target_accepted_accuracy", .90),
                                 config.get("minimum_validation_coverage", .50))
    checkpoint["training_complete"] = True
    checkpoint["validation_threshold"] = threshold
    checkpoint["synthetic_fixture"] = manifest.get("synthetic_fixture", False)
    checkpoint["pilot_only"] = bool(pilot)
    torch.save(checkpoint, run / "best.pt")
    write_json(run / "validation.json", {**classification_metrics(yv, pv.argmax(1)), "loss": val_loss,
                                         "threshold": threshold, "best_epoch": checkpoint["epoch"]})
    with (run / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(hist[0]))
        writer.writeheader()
        writer.writerows(hist)
    plot_history(hist, run / "training_curves.png")
    print(f"Saved the validation-selected checkpoint to {run / 'best.pt'}.")
    return run / "best.pt"


def plot_history(hist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    epochs = [row["epoch"] for row in hist]
    for metric, color in [("train_loss", "#003057"), ("val_loss", "#9b1b30")]:
        axes[0].plot(epochs, [row[metric] for row in hist], "o-", color=color, label=metric.replace("_", " "))
    for metric, color in [("train_accuracy", "#003057"), ("val_accuracy", "#9b1b30")]:
        axes[1].plot(epochs, [row[metric] for row in hist], "o-", color=color, label=metric.replace("_", " "))
    axes[0].set_ylabel("Cross-entropy loss")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.02)
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
