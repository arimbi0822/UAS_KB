"""Prepare a 2-class (0: Good, 1: Defect) YOLOv8 dataset from the 9-class Roboflow export.

Usage:
    python ml/prepare_dataset.py
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

DEFAULT_SOURCE = Path("ml/Corn Kernel.v6i.yolov11/train")
DEFAULT_DEST = Path("ml/dataset")

# Original Roboflow classes in Corn Kernel.v6i.yolov11/data.yaml:
#   0: Corpos Estranhos (Foreign bodies) -> Defect (1)
#   1: Danificado (Damaged)               -> Defect (1)
#   2: Inteiro (Whole kernel)             -> Good (0)
#   3: Nao Canjicado (Uncrushed/Whole)    -> Defect (1) by default (or Good if --nao-canjicado-good)
#   4: Nao Degerminado (Not degerminated) -> Defect (1)
#   5: Padrao (Standard / Good)           -> Good (0)
#   6: Pelicula (Husk / film)             -> Defect (1)
#   7: Ponto Preto (Black spot / mold)    -> Defect (1)
#   8: Trincado (Cracked)                 -> Defect (1)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split and remap 9-class Roboflow corn dataset into 2-class Good/Defect YOLO format."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--nao-canjicado-good",
        action="store_true",
        help="Map class 3 (Nao Canjicado) to Good (0) instead of Defect (1).",
    )
    return parser.parse_args()


def remap_label_file(src_label: Path, dst_label: Path, good_ids: set[int]) -> tuple[int, int]:
    good_count = 0
    defect_count = 0
    out_lines: list[str] = []

    for raw_line in src_label.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        orig_cls = int(parts[0])
        new_cls = 0 if orig_cls in good_ids else 1
        if new_cls == 0:
            good_count += 1
        else:
            defect_count += 1
        out_lines.append(" ".join([str(new_cls), *parts[1:]]))

    dst_label.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    return good_count, defect_count


def main() -> None:
    args = parse_args()
    src_images_dir = args.source / "images"
    src_labels_dir = args.source / "labels"

    if not src_images_dir.is_dir() or not src_labels_dir.is_dir():
        raise FileNotFoundError(f"Expected images/ and labels/ under {args.source}")

    good_ids = {2, 5}
    if args.nao_canjicado_good:
        good_ids.add(3)

    image_files = sorted(
        p for p in src_images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_files:
        raise RuntimeError(f"No images found in {src_images_dir}")

    rng = random.Random(args.seed)
    rng.shuffle(image_files)

    n_total = len(image_files)
    n_train = int(n_total * args.train_ratio)
    n_val = int(n_total * args.val_ratio)

    splits = {
        "train": image_files[:n_train],
        "val": image_files[n_train : n_train + n_val],
        "test": image_files[n_train + n_val :],
    }

    if args.dest.exists():
        shutil.rmtree(args.dest)

    total_good = 0
    total_defect = 0

    for split_name, files in splits.items():
        img_out_dir = args.dest / "images" / split_name
        lbl_out_dir = args.dest / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        for img_path in files:
            shutil.copy2(img_path, img_out_dir / img_path.name)
            src_lbl = src_labels_dir / f"{img_path.stem}.txt"
            dst_lbl = lbl_out_dir / f"{img_path.stem}.txt"
            if src_lbl.is_file():
                g, d = remap_label_file(src_lbl, dst_lbl, good_ids)
                total_good += g
                total_defect += d
            else:
                dst_lbl.write_text("", encoding="utf-8")

    print(
        f"Prepared {n_total} images -> "
        f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
    )
    print(f"Remapped boxes -> Good (0): {total_good}, Defect (1): {total_defect}")
    print(f"Output directory: {args.dest.resolve()}")


if __name__ == "__main__":
    main()
