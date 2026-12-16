"""Augment ml/dataset_lokal/train into ml/dataset_lokal_aug/ with 1:1 Good/Defect balance.

Generates:
1. Original 27 training images.
2. Exact-box 90/180/270-degree rotated + brightness/contrast augmented images.
3. Cut-paste kernel collages on varied backgrounds (wood-tone & light-gray/white)
   with extra Defect kernels so Good vs Defect counts are balanced ~1:1.

Validation (3 images) and Test (3 images) remain untouched to prevent data leakage.
"""

from __future__ import annotations

import collections
import pathlib
import random
import shutil

import cv2
import numpy as np

SRC_ROOT = pathlib.Path("ml/dataset_lokal")
DST_ROOT = pathlib.Path("ml/dataset_lokal_aug")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def read_yolo_labels(label_path: pathlib.Path) -> list[tuple[int, float, float, float, float]]:
    if not label_path.is_file():
        return []
    boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        cx, cy, w, h = (float(x) for x in parts[1:])
        boxes.append((cls_id, cx, cy, w, h))
    return boxes


def write_yolo_labels(
    label_path: pathlib.Path, boxes: list[tuple[int, float, float, float, float]]
) -> None:
    lines = [
        f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
        for cls_id, cx, cy, w, h in boxes
    ]
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def rotate_image_and_boxes(
    img: np.ndarray,
    boxes: list[tuple[int, float, float, float, float]],
    k: int,
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    """Rotate image k*90 degrees clockwise and transform normalized YOLO boxes."""
    k = k % 4
    if k == 0:
        return img.copy(), list(boxes)

    if k == 1:
        rot_img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        rot_boxes = [(c, 1.0 - cy, cx, h, w) for c, cx, cy, w, h in boxes]
    elif k == 2:
        rot_img = cv2.rotate(img, cv2.ROTATE_180)
        rot_boxes = [(c, 1.0 - cx, 1.0 - cy, w, h) for c, cx, cy, w, h in boxes]
    else:
        rot_img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        rot_boxes = [(c, cy, 1.0 - cx, h, w) for c, cx, cy, w, h in boxes]
    return rot_img, rot_boxes


def jitter_lighting(img: np.ndarray, rng: random.Random) -> np.ndarray:
    alpha = rng.uniform(0.84, 1.16)
    beta = rng.uniform(-16, 16)
    out = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return out


def extract_kernel_crops(
    train_images: list[pathlib.Path],
    src_labels_dir: pathlib.Path,
) -> tuple[dict[int, list[np.ndarray]], list[np.ndarray]]:
    crops: dict[int, list[np.ndarray]] = {0: [], 1: []}
    bg_patches: list[np.ndarray] = []

    for img_path in train_images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h_img, w_img = img.shape[:2]
        # Sample corner background patches (wood table)
        patch_size = min(160, h_img // 4, w_img // 4)
        if patch_size >= 40:
            bg_patches.append(img[0:patch_size, 0:patch_size].copy())
            bg_patches.append(img[h_img - patch_size : h_img, w_img - patch_size : w_img].copy())

        boxes = read_yolo_labels(src_labels_dir / f"{img_path.stem}.txt")
        for cls_id, cx, cy, w, h in boxes:
            x1 = max(0, int((cx - w / 2.0) * w_img))
            y1 = max(0, int((cy - h / 2.0) * h_img))
            x2 = min(w_img, int((cx + w / 2.0) * w_img))
            y2 = min(h_img, int((cy + h / 2.0) * h_img))
            if x2 - x1 >= 14 and y2 - y1 >= 14 and cls_id in crops:
                crops[cls_id].append(img[y1:y2, x1:x2].copy())

    return crops, bg_patches


def make_collage(
    crops: dict[int, list[np.ndarray]],
    bg_patches: list[np.ndarray],
    rng: random.Random,
    defect_ratio: float,
    light_bg: bool,
    canvas_size: int = 640,
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    if light_bg:
        tone = rng.randint(218, 242)
        canvas = np.full((canvas_size, canvas_size, 3), tone, dtype=np.uint8)
        noise = rng.randint(-6, 6)
        canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    else:
        bg = rng.choice(bg_patches)
        canvas = cv2.resize(bg, (canvas_size, canvas_size), interpolation=cv2.INTER_LINEAR)
        canvas = jitter_lighting(canvas, rng)

    placed_rects: list[tuple[int, int, int, int]] = []
    boxes: list[tuple[int, float, float, float, float]] = []
    num_kernels = rng.randint(22, 34)

    for _ in range(num_kernels * 4):
        if len(boxes) >= num_kernels:
            break
        cls_id = 1 if rng.random() < defect_ratio else 0
        if not crops[cls_id]:
            continue
        crop = rng.choice(crops[cls_id])
        scale = rng.uniform(0.85, 1.30)
        cw = max(18, min(90, int(crop.shape[1] * scale)))
        ch = max(18, min(90, int(crop.shape[0] * scale)))
        resized = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_AREA)

        # Random 90-deg rotation of crop
        rot_k = rng.randint(0, 3)
        if rot_k == 1:
            resized = cv2.rotate(resized, cv2.ROTATE_90_CLOCKWISE)
        elif rot_k == 2:
            resized = cv2.rotate(resized, cv2.ROTATE_180)
        elif rot_k == 3:
            resized = cv2.rotate(resized, cv2.ROTATE_90_COUNTERCLOCKWISE)
        ch, cw = resized.shape[:2]

        margin = 16
        if cw >= canvas_size - 2 * margin or ch >= canvas_size - 2 * margin:
            continue
        x1 = rng.randint(margin, canvas_size - margin - cw)
        y1 = rng.randint(margin, canvas_size - margin - ch)
        x2, y2 = x1 + cw, y1 + ch

        # Avoid heavy overlap
        overlaps = any(
            not (x2 + 6 <= px1 or x1 >= px2 + 6 or y2 + 6 <= py1 or y1 >= py2 + 6)
            for px1, py1, px2, py2 in placed_rects
        )
        if overlaps:
            continue

        # Feathered blend at edges so kernels sit naturally on background
        mask = np.ones((ch, cw, 1), dtype=np.float32)
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)[..., None]
        roi = canvas[y1:y2, x1:x2].astype(np.float32)
        blended = resized.astype(np.float32) * mask + roi * (1.0 - mask)
        canvas[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)

        placed_rects.append((x1, y1, x2, y2))
        cx = (x1 + cw / 2.0) / canvas_size
        cy = (y1 + ch / 2.0) / canvas_size
        boxes.append((cls_id, cx, cy, cw / canvas_size, ch / canvas_size))

    return canvas, boxes


def main() -> None:
    rng = random.Random(42)
    if DST_ROOT.exists():
        shutil.rmtree(DST_ROOT)

    # Copy val and test untouched
    for split in ("val", "test"):
        shutil.copytree(SRC_ROOT / "images" / split, DST_ROOT / "images" / split)
        shutil.copytree(SRC_ROOT / "labels" / split, DST_ROOT / "labels" / split)

    out_img_dir = DST_ROOT / "images" / "train"
    out_lbl_dir = DST_ROOT / "labels" / "train"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    src_img_dir = SRC_ROOT / "images" / "train"
    src_lbl_dir = SRC_ROOT / "labels" / "train"
    train_images = sorted(p for p in src_img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)

    counts = collections.Counter()

    def save_sample(stem: str, img: np.ndarray, boxes: list[tuple[int, float, float, float, float]]) -> None:
        cv2.imwrite(str(out_img_dir / f"{stem}.jpg"), img)
        write_yolo_labels(out_lbl_dir / f"{stem}.txt", boxes)
        for c, *_ in boxes:
            counts[c] += 1

    # 1. Original + 90/180/270 rotations with mild lighting jitter
    for idx, img_path in enumerate(train_images):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        boxes = read_yolo_labels(src_lbl_dir / f"{img_path.stem}.txt")
        save_sample(f"orig_{idx:03d}", img, boxes)

        for k in (1, 2, 3):
            r_img, r_boxes = rotate_image_and_boxes(img, boxes, k)
            r_img = jitter_lighting(r_img, rng)
            save_sample(f"rot{k * 90}_{idx:03d}", r_img, r_boxes)

    # 2. Cut-paste collages biased toward Defect to reach ~1:1 Good/Defect balance
    crops, bg_patches = extract_kernel_crops(train_images, src_lbl_dir)
    for j in range(45):
        light_bg = (j % 3 == 0)
        collage_img, collage_boxes = make_collage(
            crops=crops,
            bg_patches=bg_patches,
            rng=rng,
            defect_ratio=0.88,
            light_bg=light_bg,
        )
        if collage_boxes:
            save_sample(f"synth_{j:03d}", collage_img, collage_boxes)

    total_train_imgs = len(list(out_img_dir.glob("*.jpg")))
    print(f"Generated train images: {total_train_imgs}")
    print(f"Train box counts -> Good (0): {counts[0]}, Defect (1): {counts[1]}")


if __name__ == "__main__":
    main()
