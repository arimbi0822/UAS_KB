# CornGuard (`uaskb`) — Offline Corn Kernel Quality Detection

**CornGuard** is a 100% offline Android application for real-time corn kernel quality inspection using an on-device **YOLOv8n** TensorFlow Lite model (`yolov8n_corn.tflite` via LiteRT `1.4.0`) and **CameraX**.

## Key Features

- **2-Class Kernel Detection**: Detects and counts individual `Good` (class `0`) and `Defect` (class `1`) corn kernels in camera captures or gallery photos.
- **2x2 SAHI-lite Tiling**: Optional overlapping `2x2` grid-tiling (+ full-frame pass) with global class-agnostic NMS to improve small-kernel recall in dense pours.
- **Batch Feasibility Evaluation (`>= 80.0%`)**: Evaluates each pour and marks the batch **Feasible** (`Layak`) when `Good / Total >= 80.0%` (`Total > 0`).
- **Multi-Pour Accumulator**: Supports inspecting a thin layer across multiple pours (**Add to Batch**) and tracks cumulative `Good`, `Defect`, total kernels, and feasibility across the session.
- **Offline & Resilient**: Zero network calls or `INTERNET` permission. If `app/src/main/assets/yolov8n_corn.tflite` is not bundled yet, the app launches cleanly and guides the user without crashing.

## Quick Start: Android App

### Prerequisites
- Android Studio / JDK 11+
- Android SDK (`compileSdk 36`, `minSdk 31`, `targetSdk 36`)
- (Optional for live inference) Trained model placed at `app/src/main/assets/yolov8n_corn.tflite`

### Build & Test

On Linux/macOS:
```bash
./gradlew assembleDebug
./gradlew testDebugUnitTest
```

On Windows PowerShell:
```powershell
.\gradlew.bat assembleDebug
.\gradlew.bat testDebugUnitTest
```

## Quick Start: Training & Exporting `yolov8n_corn.tflite` (`ml/`)

The `ml/` directory contains offline Python scripts (excluded from Android Gradle builds) to train YOLOv8n on a 2-class dataset (`Good`, `Defect`) and export it to `app/src/main/assets/yolov8n_corn.tflite`.

1. Install Python `3.10+` dependencies:
   ```powershell
   pip install -r ml/requirements.txt
   ```
2. Train YOLOv8n on your YOLOv8-formatted dataset:
   ```powershell
   python ml/train_yolov8n.py --data ml/dataset.yaml --epochs 100 --batch 16
   ```
3. Export to TFLite (`imgsz=640`, `nms=False`, float32) and copy into the Android app assets:
   ```powershell
   python ml/export_tflite.py --weights ml/runs/cornguard_yolov8n/weights/best.pt --copy-to-app
   ```
4. Rebuild the Android APK (`./gradlew assembleDebug` / `.\gradlew.bat assembleDebug`).

See [ml/README.md](ml/README.md) for Roboflow export tips, quantization flags (`--half`, `--int8`), and field capture advice.

## Documentation

- [Product Requirements Document (`docs/PRD.md`)](docs/PRD.md)
- [System Architecture (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)
- [Implementation Tasks (`docs/TASKS.md`)](docs/TASKS.md)
- [ML Training & Export Guide (`ml/README.md`)](ml/README.md)
