"""Export a trained YOLOv8n .pt model to TFLite for CornGuard Android."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

DEFAULT_ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEFAULT_ML_DIR.parent
DEFAULT_WEIGHTS = DEFAULT_ML_DIR / "runs" / "cornguard_yolov8n" / "weights" / "best.pt"
DEFAULT_APP_ASSET = REPO_ROOT / "app" / "src" / "main" / "assets" / "yolov8n_corn.tflite"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export trained YOLOv8n weights (.pt) to TFLite with imgsz=640 and nms=False "
            "for CornGuard Android."
        )
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help=f"Path to trained .pt weights (default: {DEFAULT_WEIGHTS})",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Export input size; Android detector expects 640 (default: 640)",
    )

    quant_group = parser.add_mutually_exclusive_group()
    quant_group.add_argument(
        "--half",
        action="store_true",
        help="Export FP16 quantized TFLite model (smaller size, faster on supported NPUs)",
    )
    quant_group.add_argument(
        "--int8",
        action="store_true",
        help="Export INT8 quantized TFLite model (optionally pass --data for calibration)",
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Optional dataset.yaml path used for INT8 calibration",
    )
    parser.add_argument(
        "--copy-to-app",
        action="store_true",
        help=f"Copy and rename exported .tflite directly to {DEFAULT_APP_ASSET}",
    )
    parser.add_argument(
        "--app-asset-path",
        type=Path,
        default=DEFAULT_APP_ASSET,
        help=f"Destination path when --copy-to-app is set (default: {DEFAULT_APP_ASSET})",
    )
    return parser.parse_args(argv)


def resolve_exported_tflite(export_result: object, weights_path: Path, half: bool, int8: bool) -> Path:
    """Resolve the generated .tflite file path from Ultralytics export output."""
    candidate = Path(str(export_result))
    if candidate.is_file() and candidate.suffix == ".tflite":
        return candidate

    search_dirs = []
    if candidate.is_dir():
        search_dirs.append(candidate)
    saved_model_dir = weights_path.parent / f"{weights_path.stem}_saved_model"
    if saved_model_dir.is_dir():
        search_dirs.append(saved_model_dir)

    for directory in search_dirs:
        tflites = sorted(directory.glob("*.tflite"))
        if not tflites:
            continue
        preferred_tag = "int8" if int8 else ("float16" if half else "float32")
        for path in tflites:
            if preferred_tag in path.name.lower():
                return path
        return tflites[0]

    raise FileNotFoundError(
        f"Could not locate exported .tflite file from export result '{export_result}'."
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    weights_path = args.weights.resolve()

    if not weights_path.is_file():
        print(f"Error: weights file not found at '{weights_path}'.", file=sys.stderr)
        return 1

    model = YOLO(str(weights_path))
    export_kwargs: dict[str, object] = {
        "format": "tflite",
        "imgsz": args.imgsz,
        "nms": False,
        "half": args.half,
        "int8": args.int8,
    }
    if args.data is not None:
        export_kwargs["data"] = str(args.data.resolve())

    export_result = model.export(**export_kwargs)
    tflite_path = resolve_exported_tflite(
        export_result=export_result,
        weights_path=weights_path,
        half=args.half,
        int8=args.int8,
    )

    precision = "int8" if args.int8 else ("fp16" if args.half else "float32")
    print("\nTFLite export complete.")
    print(f"Exported model ({precision}): {tflite_path}")
    print(f"Android contract: input=[1, {args.imgsz}, {args.imgsz}, 3], nms=False, classes=[0: Good, 1: Defect]")

    target_path = args.app_asset_path.resolve()
    if args.copy_to_app:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tflite_path, target_path)
        print(f"Copied model to Android assets: {target_path}")
    else:
        print(
            "\nTo bundle into the Android app, copy and rename the model to:\n"
            f"  {target_path}\n"
            "Or re-run with --copy-to-app."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
