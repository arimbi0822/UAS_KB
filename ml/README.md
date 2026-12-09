# CornGuard (`ml/`) — Offline YOLOv8n Training & TFLite Export Guide

This directory contains the offline Python pipeline for training a 2-class YOLOv8n corn kernel detector and exporting it to TensorFlow Lite (`yolov8n_corn.tflite`) for offline inference in the Android app.

> Note: `ml/` is strictly offline tooling and is excluded from Android Gradle builds.

## 1. Android Model Contract

The Android `CornTfliteDetector` expects:
- **Asset path**: `app/src/main/assets/yolov8n_corn.tflite`
- **Input tensor**: `[1, 640, 640, 3]` (`FLOAT32`, NHWC, RGB normalized to `[0.0, 1.0]`, letterboxed with gray `114/255` padding)
- **Output tensor**: `[1, 6, 8400]` (or `[1, 8400, 6]`), exported with `nms=False` so Kotlin `YoloV8PostProcessor` handles NMS across single-frame and `2x2` tiled passes
- **Classes**:
  - `0`: `Good` (Layak)
  - `1`: `Defect` (Tidak Layak)

## 2. Environment Setup

Use Python `3.10+` in an isolated virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r ml/requirements.txt
```

## 3. Dataset Structure & Roboflow Export

Organize your dataset in YOLOv8 format under `ml/dataset/` (or pass a custom path via `--data`):

```text
ml/dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

### Exporting from Roboflow
1. Label corn kernels with exactly two classes: `Good` and `Defect`.
2. Export using **YOLOv8** format (`images` + `.txt` bounding-box labels).
3. Verify the exported class order matches `ml/dataset.yaml`:
   - `0: Good`
   - `1: Defect`
4. Place the extracted `train/`, `valid/` (rename to `val/` if needed), and `test/` folders into `ml/dataset/`.

## 4. Training YOLOv8n

Run training from the repository root:

```powershell
python ml/train_yolov8n.py --data ml/dataset.yaml --epochs 100 --batch 16
```

Useful options:
- `--device 0` (use CUDA GPU `0`) or `--device cpu`
- `--weights yolov8n.pt` (or resume from a checkpoint)
- `--epochs 150 --batch 32`

Best weights are saved to `ml/runs/cornguard_yolov8n/weights/best.pt`.

## 5. Exporting to TFLite & Installing in Android

Export `float32` (default, highest accuracy and widest device compatibility) and copy directly into `app/src/main/assets/yolov8n_corn.tflite`:

```powershell
python ml/export_tflite.py --weights ml/runs/cornguard_yolov8n/weights/best.pt --copy-to-app
```

Optional quantization flags:
- `--half` for FP16 (smaller APK, faster on supported devices)
- `--int8 --data ml/dataset.yaml` for INT8 quantization with calibration

If you run `export_tflite.py` without `--copy-to-app`, manually copy and rename the generated `.tflite` file to:

```text
app/src/main/assets/yolov8n_corn.tflite
```

Then rebuild the Android app (`.\gradlew.bat assembleDebug`).

## 6. Field Tips for Corn Kernel Inspection

- **Use `2x2` Grid-Tiling (SAHI-lite) for dense pours**: A full `640x640` frame can blur small kernels when many kernels are poured together. Toggling `2x2` Tiling in the app splits the photo into overlapping tiles plus a full-frame pass and merges detections with global class-agnostic NMS.
- **Spread kernels across 2–3 pours**: Instead of piling kernels several layers deep, pour a thin single layer on a contrasting surface, capture/analyze, tap **Add to Batch**, and repeat for 2–3 pours. The app aggregates `Good` and `Defect` counts across pours using the `>= 80.0%` feasibility rule.
