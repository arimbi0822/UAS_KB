"""Copy generated AI corn images, auto-label with cornguard_lokal_v3, and expand to 100 pairs.

Output ready for Roboflow upload:
  ml/generated_for_roboflow/
    data.yaml
    images/  (100 .jpg files)
    labels/  (100 .txt files in YOLOv8 format: 0=Good, 1=Defect)
"""

from __future__ import annotations

import collections
import pathlib
import random
import shutil

import cv2
import numpy as np
from ultralytics import YOLO

ARTIFACT_DIR = pathlib.Path(
    r"C:\Users\user\.gemini\antigravity\brain\e20e8321-80d1-4d86-aebd-42cf9999d023"
)
OUT_ROOT = pathlib.Path("ml/generated_for_roboflow")
MODEL_PATH = pathlib.Path("ml/runs/cornguard_lokal_v3/weights/best.pt")

Box = tuple[int, float, float, float, float]


def rotate_boxes(boxes: list[Box], k: int) -> list[Box]:
    k = k % 4
    if k == 0:
        return list(boxes)
    if k == 1:
        return [(c, 1.0 - cy, cx, h, w) for c, cx, cy, w, h in boxes]
    if k == 2:
        return [(c, 1.0 - cx, 1.0 - cy, w, h) for c, cx, cy, w, h in boxes]
    return [(c, cy, 1.0 - cx, h, w) for c, cx, cy, w, h in boxes]


def rotate_img(img: np.ndarray, k: int) -> np.ndarray:
    k = k % 4
    if k == 0:
        return img.copy()
    if k == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if k == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


def flip_h(img: np.ndarray, boxes: list[Box]) -> tuple[np.ndarray, list[Box]]:
    return cv2.flip(img, 1), [(c, 1.0 - cx, cy, w, h) for c, cx, cy, w, h in boxes]


def jitter_lighting(img: np.ndarray, rng: random.Random) -> np.ndarray:
    alpha = rng.uniform(0.84, 1.16)
    beta = rng.uniform(-16, 16)
    return np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)


def write_labels(path: pathlib.Path, boxes: list[Box]) -> None:
    lines = [f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    rng = random.Random(42)
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)

    base_dir = OUT_ROOT / "base_images"
    img_out = OUT_ROOT / "images"
    lbl_out = OUT_ROOT / "labels"
    base_dir.mkdir(parents=True, exist_ok=True)
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    (OUT_ROOT / "data.yaml").write_text(
        "nc: 2\nnames:\n  0: Good\n  1: Defect\n",
        encoding="utf-8",
    )

    ai_files = sorted(ARTIFACT_DIR.glob("ai_*.jpg"))
    if not ai_files:
        raise FileNotFoundError(f"No ai_*.jpg found in {ARTIFACT_DIR}")

    model = YOLO(str(MODEL_PATH))

    base_samples: list[tuple[str, np.ndarray, list[Box]]] = []
    for src_path in ai_files:
        dst_base = base_dir / src_path.name
        shutil.copy2(src_path, dst_base)

        img = cv2.imread(str(dst_base))
        if img is None:
            continue

        results = model.predict(source=img, imgsz=640, conf=0.25, iou=0.45, verbose=False)
        boxes: list[Box] = []
        name_lower = src_path.name.lower()
        forced_cls: int | None = None
        if "ai_good_" in name_lower:
            forced_cls = 0
        elif "ai_defect_" in name_lower:
            forced_cls = 1

        if results and results[0].boxes is not None:
            xywhn = results[0].boxes.xywhn.cpu().numpy()
            clss = results[0].boxes.cls.cpu().numpy().astype(int)
            for (cx, cy, w, h), cls_id in zip(xywhn, clss):
                final_cls = forced_cls if forced_cls is not None else int(cls_id)
                boxes.append((final_cls, float(cx), float(cy), float(w), float(h)))

        base_samples.append((src_path.stem, img, boxes))

    # Build 100 images + 100 .txt label files (rotations + flips + lighting jitter)
    counts = collections.Counter()
    variants: list[tuple[str, np.ndarray, list[Box]]] = []

    for stem, img, boxes in base_samples:
        for k in (0, 1, 2, 3):
            r_img = rotate_img(img, k)
            r_boxes = rotate_boxes(boxes, k)
            tag = f"{stem}_r{k * 90}"
            variants.append((tag, r_img if k == 0 else jitter_lighting(r_img, rng), r_boxes))

            f_img, f_boxes = flip_h(r_img, r_boxes)
            variants.append((f"{tag}_fh", jitter_lighting(f_img, rng), f_boxes))

    # Top up with extra lighting/contrast variants until exactly 100 images
    idx = 0
    while len(variants) < 100:
        stem, img, boxes = base_samples[idx % len(base_samples)]
        k = rng.randint(0, 3)
        v_img = rotate_img(img, k)
        v_boxes = rotate_boxes(boxes, k)
        if rng.random() < 0.5:
            v_img, v_boxes = flip_h(v_img, v_boxes)
        v_img = jitter_lighting(v_img, rng)
        variants.append((f"{stem}_extra_{len(variants):03d}", v_img, v_boxes))
        idx += 1

    variants = variants[:100]
    for i, (tag, v_img, v_boxes) in enumerate(variants, start=1):
        out_stem = f"corn_ai_{i:03d}"
        cv2.imwrite(str(img_out / f"{out_stem}.jpg"), v_img)
        write_labels(lbl_out / f"{out_stem}.txt", v_boxes)
        for c, *_ in v_boxes:
            counts[c] += 1

    print(f"Base AI images used: {len(base_samples)}")
    print(f"Created {len(variants)} images + labels in {OUT_ROOT}")
    print(f"Auto-labeled boxes -> Good (0): {counts[0]}, Defect (1): {counts[1]}")


if __name__ == "__main__":
    main()
