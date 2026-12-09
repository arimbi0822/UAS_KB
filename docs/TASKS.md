# Dependency-Ordered Implementation Tasks

- **Project Name**: `CornGuard (uaskb) — Offline Corn Kernel Quality Detection`
- **Status**: `ACTIVE`
- **Last Updated**: `2026-12-09`

> Execute tasks strictly in order. Do not mark `[x]` until implementation matches `docs/PRD.md` + `docs/ARCHITECTURE.md` AND verification commands pass.

## Task List

### [x] TASK-01: Gradle, Dependency Catalog, Assets & Manifest Configuration
- **Traces To**: `FR-001`, `FR-002`, `FR-003`, `NFR-001`, `NFR-005`, `ARCHITECTURE §1`, `ARCHITECTURE §2`
- **Owner Subagent**: `agentsv2-devops` / `agentsv2-backend`
- **Depends On**: `None`
- **Deliverables**:
  - Update `gradle/libs.versions.toml` with CameraX (`camera-core`, `camera-camera2`, `camera-lifecycle`, `camera-view`), LiteRT (`com.google.ai.edge.litert:litert`, with `tensorflow-lite` fallback noted if needed), `lifecycle-viewmodel-ktx`, `lifecycle-runtime-ktx`, `kotlinx-coroutines-android`, and `androidx.recyclerview`.
  - Update `app/build.gradle.kts` to enable `buildFeatures { viewBinding = true }`, add `androidResources { noCompress += "tflite" }`, and wire all new dependencies while preserving `minSdk = 31`, `targetSdk = 36`, `compileSdk = 36`, Java `11`.
  - Update `app/src/main/AndroidManifest.xml` to declare `<uses-feature android:name="android.hardware.camera" android:required="false" />` and `<uses-permission android:name="android.permission.CAMERA" />` (zero `INTERNET` permission).
  - Ensure `app/src/main/assets/` exists (with `.gitkeep` or `README.txt`) as the drop-in target for `yolov8n_corn.tflite`.
- **Acceptance Criteria**:
  - Gradle sync succeeds with zero dependency resolution errors.
  - `viewBinding = true` and `noCompress += "tflite"` are active in `app/build.gradle.kts`.
  - `AndroidManifest.xml` includes `CAMERA` permission and excludes `INTERNET`.
- **Docs-Alignment & Verification Commands**:
  - `.\gradlew.bat assembleDebug`

### [x] TASK-02: Pure-Kotlin Domain Models (`data/model/`)
- **Traces To**: `FR-004`, `FR-006`, `FR-007`, `FR-009`, `NFR-002`, `ARCHITECTURE §2`, `ARCHITECTURE §3`
- **Owner Subagent**: `agentsv2-backend`
- **Depends On**: `TASK-01`
- **Deliverables**:
  - `app/src/main/java/zoya/arimbi/uaskb/data/model/CornClass.kt` (`GOOD(0, "Good", 0xFF2E7D32L)`, `DEFECT(1, "Defect", 0xFFC62828L)`, `fromClassId(id: Int)`).
  - `app/src/main/java/zoya/arimbi/uaskb/data/model/BoundingBox.kt` (normalized `[0.0f, 1.0f]` bounds, `width`, `height`, `area`).
  - `app/src/main/java/zoya/arimbi/uaskb/data/model/DetectionResult.kt` (`box`, `cornClass`, `confidence`).
  - `app/src/main/java/zoya/arimbi/uaskb/data/model/InferenceMetrics.kt` (`preprocessMs`, `inferenceMs`, `postprocessMs`, `totalMs`, `tileCount`, `usedTiling`).
  - `app/src/main/java/zoya/arimbi/uaskb/data/model/PourRecord.kt` (`pourId`, `timestampMs`, `goodCount`, `defectCount`, `totalCount`, `goodPercentage`, `isFeasible`, `detections`, `metrics`).
  - `app/src/main/java/zoya/arimbi/uaskb/data/model/BatchSummary.kt` (`sessionId`, `pours`, `totalGood`, `totalDefect`, `totalKernels`, `goodPercentage`, `isFeasible`, `feasibilityThreshold = 80.0f`).
- **Acceptance Criteria**:
  - Zero `android.*` imports in `data/model/`.
  - All invariants from `ARCHITECTURE §3` (normalized bounds, `totalCount == goodCount + defectCount`, `80.0f` feasibility threshold) are enforced.
- **Docs-Alignment & Verification Commands**:
  - `.\gradlew.bat compileDebugKotlin`

### [x] TASK-03: Pure-Kotlin ML Pipeline & JVM Unit Tests (`ml/` + `test/`)
- **Traces To**: `FR-004`, `FR-005`, `FR-006`, `NFR-002`, `ARCHITECTURE §4.1`, `ARCHITECTURE §4.2`, `ARCHITECTURE §6`
- **Owner Subagent**: `agentsv2-backend`
- **Depends On**: `TASK-02`
- **Deliverables**:
  - `app/src/main/java/zoya/arimbi/uaskb/ml/LetterboxPreprocessor.kt` (`LetterboxMeta`, `computeLetterboxMeta`, `preprocess(bitmap, targetSize = 640)`, `mapBoxToNormalizedOriginal`).
  - `app/src/main/java/zoya/arimbi/uaskb/ml/TileSplitter.kt` (`TileSpec`, `computeTileSpecs` for `2x2` / `3x3` overlapping tiles + optional full-frame pass, `mapTileBoxToGlobal`).
  - `app/src/main/java/zoya/arimbi/uaskb/ml/YoloV8PostProcessor.kt` (`parseOutput` supporting `[1, 6, 8400]` and `[1, 8400, 6]` plus `[0..1]` vs `[0..640]` auto-scaling, `applyNms` class-agnostic IoU NMS).
  - `app/src/main/java/zoya/arimbi/uaskb/ml/BatchQualityEvaluator.kt` (`evaluatePour`, `summarizeBatch` with `>= 80.0%` rule and `0`-kernel guard).
  - Unit tests in `app/src/test/java/zoya/arimbi/uaskb/ml/`:
    - `LetterboxPreprocessorTest.kt`
    - `TileSplitterTest.kt`
    - `YoloV8PostProcessorTest.kt`
    - `BatchQualityEvaluatorTest.kt`
- **Acceptance Criteria**:
  - Post-processing, letterbox math, tile mapping, and batch scoring run purely on JVM without Android framework or `.tflite` asset.
  - All unit tests cover edge cases (`0` detections, `79.9%` vs `80.0%` feasibility boundary, transposed vs non-transposed YOLOv8 tensors, `NaN`/degenerate boxes, cross-tile NMS).
- **Docs-Alignment & Verification Commands**:
  - `.\gradlew.bat testDebugUnitTest`

### [x] TASK-04: Android TFLite Detector & Bitmap Utilities (`CornTfliteDetector`, `ModelAssetStatus`, `BitmapUtils`)
- **Traces To**: `FR-001`, `FR-002`, `FR-003`, `FR-004`, `FR-005`, `NFR-001`, `NFR-003`, `ARCHITECTURE §4.2`, `ARCHITECTURE §5`
- **Owner Subagent**: `agentsv2-backend`
- **Depends On**: `TASK-03`
- **Deliverables**:
  - `app/src/main/java/zoya/arimbi/uaskb/ml/ModelAssetStatus.kt` (`Ready`, `ModelNotFound`, `ModelLoadError`).
  - `app/src/main/java/zoya/arimbi/uaskb/ml/CornTfliteDetector.kt` (`initialize()`, `detect(bitmap, useTiling, confThreshold, iouThreshold)`, `close()`, `Mutex`-guarded `Dispatchers.Default` inference, single-frame & `2x2`+full-frame tiled pass).
  - `app/src/main/java/zoya/arimbi/uaskb/util/BitmapUtils.kt` (safe URI decoding with EXIF orientation correction, max-edge `1920px` downsampling, CameraX `ImageProxy` -> `Bitmap` with rotation).
- **Acceptance Criteria**:
  - Missing `app/src/main/assets/yolov8n_corn.tflite` returns `ModelAssetStatus.ModelNotFound("yolov8n_corn.tflite")` without throwing exceptions.
  - Inference runs off the main thread and releases `Interpreter` cleanly on `close()`.
  - Oversized bitmaps are downsampled before tiling to prevent `OutOfMemoryError`.
- **Docs-Alignment & Verification Commands**:
  - `.\gradlew.bat compileDebugKotlin`

### [x] TASK-05: Material 3 UI, CameraX, Overlay & Multi-Pour Session (`ui/` + `res/`)
- **Traces To**: `FR-001`, `FR-002`, `FR-003`, `FR-005`, `FR-006`, `FR-007`, `FR-008`, `FR-009`, `NFR-004`, `ARCHITECTURE §2`, `ARCHITECTURE §3`, `ARCHITECTURE §4.2`
- **Owner Subagent**: `agentsv2-frontend`
- **Depends On**: `TASK-04`
- **Deliverables**:
  - `app/src/main/java/zoya/arimbi/uaskb/ui/MainUiState.kt` (`StateFlow` UI state contract).
  - `app/src/main/java/zoya/arimbi/uaskb/ui/MainViewModel.kt` (model initialization, image analysis, live confidence threshold re-filtering, `2x2` tiling toggle, multi-pour `addCurrentPourToBatch()` & `resetBatch()`).
  - `app/src/main/java/zoya/arimbi/uaskb/ui/DetectionOverlayView.kt` (`FIT_CENTER` coordinate projection, green `#2E7D32` / red `#C62828` bounding boxes with class + confidence pill labels).
  - `app/src/main/java/zoya/arimbi/uaskb/ui/PourHistoryAdapter.kt` + `app/src/main/res/layout/item_pour_record.xml`.
  - `app/src/main/java/zoya/arimbi/uaskb/ui/MainActivity.kt` + `app/src/main/res/layout/activity_main.xml` (Material 3 layout: missing-model banner, CameraX `PreviewView` + capture button, Gallery `PickVisualMedia` button, `DetectionOverlayView` result view, `2x2` tiling switch, confidence threshold `Slider`, Summary Card with Good/Defect/Total counts, Good %, `FEASIBLE (Layak)` / `NOT FEASIBLE (Tidak Layak)` badge, inference time `ms`, and Multi-Pour Batch Accumulator + Reset).
  - `app/src/main/res/values/strings.xml` and `app/src/main/res/values/colors.xml` updated with domain strings and semantic colors.
- **Acceptance Criteria**:
  - App launches cleanly even when `yolov8n_corn.tflite` is missing, displaying the status banner and disabling inference triggers.
  - Camera permission denial disables CameraX preview gracefully while keeping Gallery import usable.
  - Adjusting the confidence slider updates rendered boxes, counts, `Good %`, and feasibility badge immediately.
  - Adding 2–3 pours updates cumulative `BatchSummary` counts and combined feasibility.
- **Docs-Alignment & Verification Commands**:
  - `.\gradlew.bat lintDebug assembleDebug`

### [x] TASK-06: Offline Python ML Training & TFLite Export Pipeline (`ml/`)
- **Traces To**: `FR-010`, `ARCHITECTURE §2`, `ARCHITECTURE §4.1`, `ARCHITECTURE §4.3`
- **Owner Subagent**: `agentsv2-backend`
- **Depends On**: `TASK-01`
- **Deliverables**:
  - `ml/dataset.yaml` (`nc: 2`, `names: ['Good', 'Defect']`).
  - `ml/requirements.txt` (`ultralytics`, `tensorflow`, `onnx`, `onnx2tf`, etc.).
  - `ml/train_yolov8n.py` (CLI training script for `yolov8n.pt` at `imgsz=640`).
  - `ml/export_tflite.py` (exports `best.pt` with `format="tflite"`, `imgsz=640`, `nms=False`, supporting `float32` default as well as optional `fp16` / `int8`, and prints copy instructions to `app/src/main/assets/yolov8n_corn.tflite`).
  - `ml/README.md` (end-to-end dataset prep, Roboflow/YOLO format guide, training, TFLite export, and Android asset placement instructions).
- **Acceptance Criteria**:
  - Scripts align with the Android TFLite contract (`[1, 640, 640, 3]` input, `nms=False`, 2 classes `Good` and `Defect`).
  - `ml/` is not included in Android Gradle source sets.
- **Docs-Alignment & Verification Commands**:
  - `python -m py_compile ml/train_yolov8n.py ml/export_tflite.py` (if Python is available in environment)

### [x] TASK-07: Full Verification, Docs-Alignment & Review Readiness
- **Traces To**: `FR-001`–`FR-010`, `NFR-001`–`NFR-005`, `ARCHITECTURE §6`
- **Owner Subagent**: `agentsv2-qa` / `agentsv2-reviewer`
- **Depends On**: `TASK-05`, `TASK-06`
- **Deliverables**:
  - Clean run of unit tests, Android lint, and debug APK build with all tasks verified against `docs/PRD.md` and `docs/ARCHITECTURE.md`.
- **Acceptance Criteria**:
  - Zero test failures, zero lint errors blocking build, and 100% traceability from `PRD.md` -> `ARCHITECTURE.md` -> `TASKS.md` -> code.
- **Docs-Alignment & Verification Commands**:
  - `.\gradlew.bat testDebugUnitTest`
  - `.\gradlew.bat lintDebug assembleDebug`
