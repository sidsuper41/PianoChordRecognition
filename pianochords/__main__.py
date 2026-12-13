import argparse
import json
from pathlib import Path

from .common import CLASSES


def parser():
    cli = argparse.ArgumentParser(description="Piano chord shape classification")
    commands = cli.add_subparsers(dest="command", required=True)
    cmd = commands.add_parser("init-data", help="Create the fixed session split and randomized recording plan")
    cmd.add_argument("--data", default="data")
    cmd = commands.add_parser("show-plan", help="Show the 12 recordings for one session")
    cmd.add_argument("--data", default="data")
    cmd.add_argument("--session", type=int, required=True)
    for name in ["capture", "import-phone"]:
        cmd = commands.add_parser(name)
        cmd.add_argument("--data", default="data")
        cmd.add_argument("--session", type=int, required=True)
        cmd.add_argument("--lighting", required=True)
        cmd.add_argument("--position", default="overhead")
        cmd.add_argument("--notes", default="")
        if name == "capture":
            cmd.add_argument("--camera", type=int, default=0)
            cmd.add_argument("--seconds", type=float, default=6)
        else:
            cmd.add_argument("--source", required=True)
    cmd = commands.add_parser("prepare", help="Extract ten spaced frames per clip")
    cmd.add_argument("--data", default="data")
    cmd.add_argument("--allow-partial", action="store_true", help="Pilot inspection only; not the full experiment")
    cmd = commands.add_parser("audit", help="Check counts, session separation, image hashes, and labels")
    cmd.add_argument("--data", default="data")
    cmd = commands.add_parser("contact-sheets", help="Show one crop per clip for human label checking")
    cmd.add_argument("--data", default="data")
    cmd.add_argument("--output", default="data/label_review")
    cmd = commands.add_parser("download-weights")
    cmd.add_argument("--output", default="weights/resnet18-f37072fd.pth")
    cmd = commands.add_parser("train")
    cmd.add_argument("--data", default="data")
    cmd.add_argument("--config", required=True)
    cmd.add_argument("--run", required=True)
    cmd.add_argument("--pilot", action="store_true", help="Explicit incomplete-data diagnostic; excluded from final evaluation")
    cmd.add_argument("--weights", default="weights/resnet18-f37072fd.pth")
    cmd.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    cmd = commands.add_parser("train-all", help="Train the baseline, main model, and controlled ablation")
    cmd.add_argument("--data", default="data")
    cmd.add_argument("--runs", default="runs")
    cmd.add_argument("--weights", default="weights/resnet18-f37072fd.pth")
    cmd.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    cmd = commands.add_parser("freeze", help="Lock validation-selected checkpoints before the test evaluation")
    cmd.add_argument("--data", default="data")
    cmd.add_argument("--runs", default="runs")
    cmd.add_argument("--output", default="results/freeze.json")
    cmd = commands.add_parser("evaluate", help="Evaluate all frozen runs on the same test sessions")
    cmd.add_argument("--data", default="data")
    cmd.add_argument("--freeze", default="results/freeze.json")
    cmd.add_argument("--output", default="results/test")
    cmd.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    cmd.add_argument("--allow-repeat", action="store_true")
    cmd = commands.add_parser("predict")
    cmd.add_argument("--checkpoint", required=True)
    cmd.add_argument("--image", required=True)
    cmd.add_argument("--allow-pilot", action="store_true", help="Permit a clearly preliminary checkpoint")
    cmd.add_argument("--roi")
    cmd.add_argument("--output")
    cmd.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    cmd = commands.add_parser("demo")
    group = cmd.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint")
    group.add_argument("--freeze")
    cmd.add_argument("--video")
    cmd.add_argument("--camera", type=int, default=0)
    cmd.add_argument("--roi")
    cmd.add_argument("--output")
    cmd.add_argument("--target", default="C_major", choices=CLASSES)
    cmd.add_argument("--headless", action="store_true")
    cmd.add_argument("--allow-pilot", action="store_true", help="Label this diagnostic demo as a preliminary pilot")
    cmd.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    return cli


def main():
    args = parser().parse_args()
    if args.command == "init-data":
        from .capture import make_plan
        make_plan(args.data)
    elif args.command == "show-plan":
        from .capture import session_plan
        for row in session_plan(args.data, args.session):
            print(f"{row['order']:>2}. {row['chord']:8s} {row['notes']:10s} -> {row['filename']}")
    elif args.command == "capture":
        from .capture import capture_session
        capture_session(args.data, args.session, args.camera, args.seconds, args.lighting, args.position, args.notes)
    elif args.command == "import-phone":
        from .capture import import_phone
        import_phone(args.data, args.session, args.source, args.lighting, args.position, args.notes)
    elif args.command in ["prepare", "audit"]:
        from .data import prepare_dataset, audit_dataset
        data_summary = prepare_dataset(args.data, allow_partial=args.allow_partial) if args.command == "prepare" else audit_dataset(args.data)
        print(json.dumps(data_summary, indent=2))
    elif args.command == "download-weights":
        from .models import download_pretrained
        print(download_pretrained(args.output))
    elif args.command == "contact-sheets":
        from .data import contact_sheets
        contact_sheets(args.data, args.output)
    elif args.command in ["train", "train-all"]:
        from .train import train_model
        if args.command == "train":
            train_model(args.data, args.config, args.run, args.weights, args.device, pilot=args.pilot)
        else:
            for name in ["baseline", "main", "no_augmentation"]:
                train_model(args.data, Path("configs") / f"{name}.json", Path(args.runs) / name, args.weights, args.device)
    elif args.command == "freeze":
        from .evaluate import freeze_experiments
        freeze_experiments(args.data, args.runs, args.output)
    elif args.command == "evaluate":
        from .evaluate import evaluate_frozen
        evaluate_frozen(args.data, args.freeze, args.output, args.device, args.allow_repeat)
    elif args.command == "predict":
        from .common import read_json
        from .demo import predict_image
        roi_info = read_json(args.roi) if args.roi else None
        roi = roi_info["roi"] if isinstance(roi_info, dict) else roi_info
        print(json.dumps(predict_image(args.checkpoint, args.image, args.output, args.device, roi, args.allow_pilot), indent=2))
    elif args.command == "demo":
        from .demo import frozen_checkpoint, run_demo
        checkpoint = frozen_checkpoint(args.freeze) if args.freeze else args.checkpoint
        print(json.dumps(run_demo(checkpoint, args.camera, args.video, args.output, args.target,
                                  args.roi, args.device, args.headless, allow_pilot=args.allow_pilot), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as error:
        raise SystemExit(f"Error: {error}")
