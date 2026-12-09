# Product Requirements Document (PRD)

- **Project Name**: `Offline Corn Kernel Quality Detection (UAS Kecerdasan Buatan)`
- **Status**: `APPROVED`
- **Owner**: `AgentsV2 PM`
- **Last Updated**: `2026-12-09`

## 1. Problem Statement & Goals

- **Problem**: Manual visual inspection of corn kernels for quality grading is slow, subjective, and inconsistent when evaluating batches of kernels poured onto arbitrary surfaces. Farmers, grain inspectors, and academic evaluators need a fast, objective, and 100% offline mobile tool that can detect multiple corn kernels in a single frame, classify each kernel as `Good` (Layak) or `Defect` (Tidak Layak), and compute an overall batch feasibility verdict without requiring internet connectivity.
- **Target Users**:
  - **Primary**: Agricultural students, lecturers/examiners (UAS Kecerdasan Buatan), and smallholder corn farmers/graders performing on-site batch quality checks on Android devices (`minSdk 31+`).
  - **Secondary**: ML practitioners/developers training and exporting custom YOLOv8n models into the Android app via the `ml/` pipeline.
- **Success Metrics**:
  - 100% offline on-device inference (zero network calls required for detection or batch scoring).
  - Multi-object detection of `Good` (Class `0`) and `Defect` (Class `1`) kernels from both live CameraX capture and gallery images, with optional 2x2 / 3x3 overlapping grid-tiling (SAHI-inspired) for dense/small-kernel pours.
  - Deterministic batch feasibility calculation (`FEASIBLE (Layak)` when `goodRatio >= 80.0%` and `totalCount > 0`, otherwise `NOT FEASIBLE (Tidak Layak)`).
  - Graceful missing-model UX when `app/src/main/assets/yolov8n_corn.tflite` is absent, while keeping all post-processing, NMS, tiling, and batch-scoring unit tests green.

## 2. Scope

### In Scope
- **Existing Android Baseline (`zoya.arimbi.uaskb`)**:
  - Kotlin Android application configured with `minSdk = 31`, `targetSdk = 36`, `compileSdk = 36`, AGP `9.0.1`, Java 11, XML Views + Material 3 (`MainActivity` launcher).
- **On-Device YOLOv8n TFLite Inference**:
  - Offline TFLite model loading from `app/src/main/assets/yolov8n_corn.tflite` with YOLOv8 output tensor decoding, confidence thresholding, and Non-Maximum Suppression (NMS).
  - Two-class detection: Class `0` = `Good` (Layak), Class `1` = `Defect` (Tidak Layak).
- **Input Modes**:
  - Live Camera preview and capture via CameraX (supports arbitrary backgrounds/surfaces and slightly overlapping kernels).
  - Gallery image import via Android Photo Picker / `ActivityResultContracts`.
  - Optional SAHI-inspired overlapping grid-tiling toggle (`Off`, `2x2`, `3x3`) with global cross-tile NMS for small kernels in full-cup/batch pours.
- **Visual Output & Interactive Controls**:
  - Image overlay rendering bounding boxes, class labels (`Good` / `Defect`), and confidence scores (green for `Good`, red/amber for `Defect`).
  - Summary card displaying `Good` count, `Defect` count, `Total` count, `Good` percentage, Batch Feasibility badge (`FEASIBLE (Layak)` / `NOT FEASIBLE (Tidak Layak)`), inference time (`ms`), and a live confidence threshold slider.
  - Multi-pour batch session accumulator (add Pour 1, Pour 2, Pour 3, ... into a single combined batch feasibility calculation, with reset/clear support).
- **Missing-Model Resilience**:
  - Clear status banner and actionable instructions when `yolov8n_corn.tflite` is not yet bundled in `app/src/main/assets/`, preventing crashes and allowing UI/test verification.
- **ML Training & Export Pipeline (`ml/`)**:
  - Python scripts and documentation (`ml/train_yolov8n.py`, `ml/export_tflite.py`, `ml/requirements.txt`, `ml/README.md`) to train YOLOv8n on a custom YOLO/Roboflow dataset and export `yolov8n_corn.tflite` (`fp16`, `int8`, or `float32`) to `app/src/main/assets/`.

### Out of Scope
- Cloud-based inference, remote APIs, user authentication, or telemetry/analytics uploads.
- Automated hardware feeder/conveyor integration or continuous video-stream tracking across frames with object IDs.
- Multi-class disease taxonomy beyond the 2-class (`Good`, `Defect`) schema.
- Bundling a pre-trained proprietary dataset or shipping a large trained model binary directly in source control if the user has not yet trained it (handled via `ml/` pipeline and missing-model banner).

## 3. Functional Requirements

| ID | Requirement | Priority | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| `FR-001` | **Offline TFLite Model Loading & Missing-Model Handling** | `P0` | **Given** the app launches, **When** `app/src/main/assets/yolov8n_corn.tflite` exists, **Then** the interpreter initializes offline without network access. **When** the model file is missing or unreadable, **Then** the app displays a clear non-crashing status banner with placement instructions and disables inference actions gracefully. |
| `FR-002` | **Live CameraX Preview & Capture** | `P0` | **Given** camera permission is granted, **When** the user selects Live Camera mode, **Then** CameraX displays a live preview and allows capturing a frame on any surface (including slightly overlapping kernels) for YOLOv8n inference. **When** permission is denied, **Then** a clear rationale and fallback to Gallery import are shown. |
| `FR-003` | **Gallery Image Import** | `P0` | **Given** the user is on the main screen, **When** the user taps Gallery Import and selects an image, **Then** the image is decoded safely (EXIF orientation respected, memory-bounded) and passed to the YOLOv8n detection pipeline. |
| `FR-004` | **YOLOv8n Two-Class Detection & NMS** | `P0` | **Given** an input bitmap and loaded TFLite model, **When** inference runs, **Then** the post-processor decodes YOLOv8 output tensors into bounding boxes for Class `0` (`Good`) and Class `1` (`Defect`), applies confidence filtering and IoU-based NMS, and records inference time in milliseconds (`ms`). |
| `FR-005` | **Optional Grid-Tiling Mode (SAHI-Inspired)** | `P1` | **Given** the user toggles Grid-Tiling (`Off`, `2x2`, or `3x3` overlapping tiles), **When** an image is analyzed, **Then** the image is split into overlapping tiles, each tile runs through YOLOv8n, coordinates are mapped back to the full image, and cross-tile NMS removes duplicate detections on tile boundaries. |
| `FR-006` | **Batch Feasibility Calculation** | `P0` | **Given** detection counts `goodCount` and `defectCount`, **When** batch scoring runs, **Then** `totalCount = goodCount + defectCount`, `goodRatio = (goodCount / totalCount) * 100%` (or `0.0%` if `totalCount == 0`), and status is `FEASIBLE (Layak)` if `totalCount > 0 && goodRatio >= 80.0%`, else `NOT FEASIBLE (Tidak Layak)`. |
| `FR-007` | **Bounding Box Overlay & Summary Card** | `P0` | **Given** completed detection results, **When** rendered on screen, **Then** bounding boxes with class label and confidence score are overlaid on the image (green for `Good`, red/amber for `Defect`), and the Summary Card displays `Good` count, `Defect` count, `Total` count, `Good %`, Batch Feasibility badge, and inference time (`ms`). |
| `FR-008` | **Live Confidence Threshold Slider** | `P1` | **Given** detections have been produced for the current image, **When** the user adjusts the confidence threshold slider, **Then** displayed bounding boxes, counts, `Good %`, and Batch Feasibility badge update immediately according to the new threshold without crashing. |
| `FR-009` | **Multi-Pour Batch Session Accumulator** | `P1` | **Given** an analyzed pour result, **When** the user taps "Add to Batch" across 2–3 (or more) pours, **Then** the session accumulator sums `goodCount` and `defectCount` across all added pours, displays per-pour/cumulative counts, and computes combined batch feasibility using the `>= 80.0%` rule; a "Reset Batch" action clears the session. |
| `FR-010` | **Python ML Training & TFLite Export Pipeline (`ml/`)** | `P1` | **Given** a YOLO/Roboflow 2-class (`Good`, `Defect`) dataset, **When** the user follows `ml/README.md` and runs `ml/train_yolov8n.py` and `ml/export_tflite.py` with `ml/requirements.txt`, **Then** a compatible `yolov8n_corn.tflite` (`fp16`, `int8`, or `float32`) is produced for placement in `app/src/main/assets/`. |

## 4. Non-Functional Requirements

| ID | Category | Requirement | Target / Verification |
| :--- | :--- | :--- | :--- |
| `NFR-001` | Offline & Privacy | Zero network permissions or cloud calls required for core detection, gallery import, or batch scoring. | Verified by `AndroidManifest.xml` inspection and offline airplane-mode execution. |
| `NFR-002` | Reliability & Testability | Post-processing (YOLOv8 tensor decoding, NMS, tile coordinate mapping/cross-tile NMS, and batch feasibility math) must be pure Kotlin/JVM-testable without requiring the `.tflite` asset. | All unit tests in `app/src/test/` pass via `./gradlew testDebugUnitTest`. |
| `NFR-003` | Performance & Memory | Inference and UI updates run off the main thread (`Dispatchers.Default` / `ExecutorService`), with bounded bitmap downsampling to prevent `OutOfMemoryError` on high-res camera/gallery photos. | Verified by code review, background threading checks, and instrumentation/device runs. |
| `NFR-004` | Usability & Accessibility | Material 3 XML layout with clear Indonesian/English domain labels (`Good / Layak`, `Defect / Tidak Layak`, `FEASIBLE (Layak)`, `NOT FEASIBLE (Tidak Layak)`), high-contrast status badges, and responsive layout across screen sizes. | Verified by UI layout inspection and manual/UI checks. |
| `NFR-005` | Build & Compatibility | Must compile and pass lint/unit tests on existing project configuration (`zoya.arimbi.uaskb`, `minSdk = 31`, `targetSdk = 36`, `compileSdk = 36`, AGP `9.0.1`, Java 11). | `./gradlew assembleDebug` and `./gradlew testDebugUnitTest` succeed with exit code 0. |
