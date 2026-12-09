"""Train a 2-class YOLOv8n corn kernel quality detector (Good vs Defect)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

DEFAULT_ML_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_YAML = DEFAULT_ML_DIR / "dataset.yaml"
DEFAULT_RUNS_DIR = DEFAULT_ML_DIR / "runs"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLOv8n on the 2-class CornGuard dataset (0: Good, 1: Defect)."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_YAML,
        help=f"Path to YOLO dataset.yaml (default: {DEFAULT_DATA_YAML})",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="yolov8n.pt",
        help="Initial pretrained weights or checkpoint (default: yolov8n.pt)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs (default: 100)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size (default: 16)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Training image size; must match Android TFLite input 640 (default: 640)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device, e.g. '0', '0,1', or 'cpu' (default: auto)",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=DEFAULT_RUNS_DIR,
        help=f"Directory to save training runs (default: {DEFAULT_RUNS_DIR})",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="cornguard_yolov8n",
        help="Run name inside --project (default: cornguard_yolov8n)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Early stopping patience in epochs (default: 20)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_path = args.data.resolve()

    if not data_path.is_file():
        print(f"Error: dataset config not found at '{data_path}'.", file=sys.stderr)
        return 1

    model = YOLO(args.weights)
    train_kwargs: dict[str, object] = {
        "data": str(data_path),
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "project": str(args.project.resolve()),
        "name": args.name,
        "patience": args.patience,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)

    save_dir = Path(getattr(results, "save_dir", args.project / args.name))
    best_pt = save_dir / "weights" / "best.pt"
    print("\nTraining complete.")
    print(f"Best weights: {best_pt}")
    print(
        "Next step:\n"
        f"  python ml/export_tflite.py --weights \"{best_pt}\" --copy-to-app"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
