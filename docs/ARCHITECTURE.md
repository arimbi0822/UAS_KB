# System Architecture Specification

- **Project Name**: `CornGuard (uaskb) — On-Device Corn Kernel Quality Classifier`
- **Status**: `APPROVED`
- **Owner**: `AgentsV2 Architect`
- **Last Updated**: `2026-12-09`

## 1. Technology Stack & Runtime

- **Language / Runtime**:
  - **Android App**: Kotlin (JVM target `11`), Android Gradle Plugin `9.0.1`, Gradle `9.1.0`, `compileSdk = 36`, `minSdk = 31`, `targetSdk = 36`.
  - **ML Training & Export (Offline)**: Python `3.10+`, Ultralytics (`yolov8n`), PyTorch, TensorFlow / `onnx2tf` (for TFLite export).
- **Framework(s) & Libraries**:
  - **UI & Jetpack**: `androidx.core:core-ktx` (`1.16.0`), `androidx.appcompat` (`1.8.0`), `androidx.activity` / `androidx.activity:activity-ktx` (`1.10.1`), `androidx.constraintlayout` (`2.2.2`), `androidx.recyclerview:recyclerview` (`1.4.0`), `androidx.lifecycle:lifecycle-viewmodel-ktx` & `androidx.lifecycle:lifecycle-runtime-ktx` (`2.9.0`), Material 3 (`com.google.android.material:material` `1.14.0`), ViewBinding (`buildFeatures { viewBinding = true }`).
  - **Camera**: CameraX (`androidx.camera:camera-core`, `camera-camera2`, `camera-lifecycle`, `camera-view`, version `1.5.2`).
  - **On-Device ML Runtime**: LiteRT (`com.google.ai.edge.litert:litert` `1.4.0`) with `androidResources { noCompress += "tflite" }`.
  - **Concurrency**: Kotlin Coroutines (`org.jetbrains.kotlinx:kotlinx-coroutines-android` `1.10.2`) + `StateFlow`.
- **Persistence / External Services**:
  - **100% Offline On-Device Inference**: No backend API, no cloud inference, and no `INTERNET` permission required.
  - **Model Asset**: Bundled TFLite model at `app/src/main/assets/yolov8n_corn.tflite` (user-supplied from `ml/export_tflite.py`).
  - **Session State**: In-memory multi-pour `BatchSummary` and `PourRecord` list managed by `MainViewModel` (`StateFlow`).
- **Brownfield Baseline vs. Planned Deltas**:
  - *Existing Baseline*: `app/build.gradle.kts` (`compileSdk 36`, `minSdk 31`, `targetSdk 36`, Java 11, AGP 9.0.1), `gradle/libs.versions.toml`, `MainActivity.kt` (empty edge-to-edge template), `activity_main.xml` (default `TextView`), `AndroidManifest.xml` (no camera permission).
  - *Planned Deltas*: Enable `viewBinding = true` and `noCompress += "tflite"` in `app/build.gradle.kts`; add CameraX, LiteRT, Lifecycle, and Coroutines dependencies in `gradle/libs.versions.toml`; declare `android.hardware.camera` (optional) and `android.permission.CAMERA` in `AndroidManifest.xml`; implement `data/model/`, `ml/`, `ui/`, `util/`, and `ml/*.py`.

## 2. Directory Structure & Module Boundaries

```text
uaskb/
├── docs/
│   ├── PRD.md
│   ├── ARCHITECTURE.md
│   └── TASKS.md
├── ml/                                      # Offline Python training & TFLite export (not packaged in APK)
│   ├── dataset.yaml                         # 2-class Ultralytics dataset config (Good, Defect)
│   ├── export_tflite.py                     # Exports best.pt -> yolov8n_corn.tflite (imgsz=640, nms=False)
│   ├── requirements.txt                     # Python training & export dependencies
│   ├── train_yolov8n.py                     # YOLOv8n training script
│   └── README.md                            # Dataset & export instructions
├── gradle/
│   └── libs.versions.toml                   # Centralized dependency catalog
└── app/
    ├── build.gradle.kts                     # App build config (viewBinding, noCompress "tflite")
    └── src/
        ├── main/
        │   ├── AndroidManifest.xml          # CAMERA permission, allowBackup="false", MainActivity launcher
        │   ├── assets/                      # Drop-in location for yolov8n_corn.tflite
        │   ├── java/zoya/arimbi/uaskb/
        │   │   ├── data/
        │   │   │   └── model/               # Pure Kotlin domain & UI state models (no android.* imports)
        │   │   │       ├── BatchSummary.kt
        │   │   │       ├── BoundingBox.kt
        │   │   │       ├── CornClass.kt
        │   │   │       ├── DetectionResult.kt
        │   │   │       ├── InferenceMetrics.kt
        │   │   │       └── PourRecord.kt
        │   │   ├── ml/                      # Preprocessing, TFLite inference, tiling, post-processing, evaluation
        │   │   │   ├── BatchQualityEvaluator.kt
        │   │   │   ├── CornTfliteDetector.kt
        │   │   │   ├── LetterboxPreprocessor.kt
        │   │   │   ├── ModelAssetStatus.kt
        │   │   │   ├── TileSplitter.kt
        │   │   │   └── YoloV8PostProcessor.kt
        │   │   ├── ui/                      # Presentation layer (Views, ViewModel, Adapters)
        │   │   │   ├── DetectionOverlayView.kt
        │   │   │   ├── MainActivity.kt
        │   │   │   ├── MainUiState.kt
        │   │   │   ├── MainViewModel.kt
        │   │   │   └── PourHistoryAdapter.kt
        │   │   └── util/                    # Android Bitmap & CameraX ImageProxy helpers
        │   │       └── BitmapUtils.kt
        │   └── res/
        │       └── layout/
        │           ├── activity_main.xml
        │           └── item_pour_record.xml
        └── test/
            └── java/zoya/arimbi/uaskb/      # Pure JVM unit tests
                ├── ml/
                │   ├── BatchQualityEvaluatorTest.kt
                │   ├── LetterboxPreprocessorTest.kt
                │   ├── TileSplitterTest.kt
                │   └── YoloV8PostProcessorTest.kt
```

### Layer Dependency Rules

1. **`data/model/`** has **zero** dependencies on `android.*`, `ml/`, `ui/`, or `util/`. All models are pure Kotlin data classes/enums so they can be tested on the JVM without Robolectric.
2. **`ml/`** depends only on `data/model/`. Pure math classes (`YoloV8PostProcessor`, `BatchQualityEvaluator`, coordinate math in `LetterboxPreprocessor` and `TileSplitter`) must remain Android-agnostic; only `CornTfliteDetector` and `Bitmap` pixel extraction interact with `android.graphics.Bitmap`, `AssetManager`, and LiteRT `Interpreter`.
3. **`util/`** depends only on Android framework graphics/media APIs (`Bitmap`, `ImageProxy`, `Matrix`, `ExifInterface`).
4. **`ui/`** depends on `data/model/`, `ml/`, and `util/`. `MainActivity` observes `MainViewModel.uiState` and renders state; it must never contain tensor parsing, NMS, or quality-threshold logic.
5. **`ml/` (root Python directory)** is strictly offline tooling and must never be referenced by Gradle source sets.

## 3. Data Models & Schemas

All bounding boxes are stored in **normalized `[0.0f, 1.0f]` coordinates** relative to the original captured/selected image dimensions (`width`, `height`), decoupled from screen or `640x640` tensor dimensions.

| Type | Package | Fields & Types | Constraints / Invariants |
| :--- | :--- | :--- | :--- |
| `CornClass` | `data/model` | `GOOD(classId = 0, label = "Good", colorHex = 0xFF2E7D32L)`, `DEFECT(classId = 1, label = "Defect", colorHex = 0xFFC62828L)` | `fromClassId(id: Int): CornClass?` returns `null` for unknown IDs. |
| `BoundingBox` | `data/model` | `left: Float`, `top: Float`, `right: Float`, `bottom: Float` | Clamped to `[0.0f, 1.0f]`; `left < right` and `top < bottom`; exposes computed `width`, `height`, `area`. |
| `DetectionResult` | `data/model` | `box: BoundingBox`, `cornClass: CornClass`, `confidence: Float` | `confidence` in `(0.0f, 1.0f]`. |
| `InferenceMetrics` | `data/model` | `preprocessMs: Long`, `inferenceMs: Long`, `postprocessMs: Long`, `totalMs: Long`, `tileCount: Int`, `usedTiling: Boolean` | All durations `>= 0L`; `tileCount >= 1`. |
| `PourRecord` | `data/model` | `pourId: Int`, `timestampMs: Long`, `goodCount: Int`, `defectCount: Int`, `totalCount: Int`, `goodPercentage: Float`, `isFeasible: Boolean`, `detections: List<DetectionResult>`, `metrics: InferenceMetrics` | `totalCount == goodCount + defectCount`; `isFeasible == (totalCount > 0 && goodPercentage >= 80.0f)`. |
| `BatchSummary` | `data/model` | `sessionId: String`, `pours: List<PourRecord>`, `totalGood: Int`, `totalDefect: Int`, `totalKernels: Int`, `goodPercentage: Float`, `isFeasible: Boolean`, `feasibilityThreshold: Float = 80.0f` | `totalKernels == totalGood + totalDefect`; `goodPercentage = if (totalKernels == 0) 0f else (totalGood * 100f) / totalKernels`; `isFeasible = totalKernels > 0 && goodPercentage >= feasibilityThreshold`. |
| `ModelAssetStatus` | `ml` | Sealed interface: `Ready(assetPath: String, inputWidth: Int, inputHeight: Int, isTransposedOutput: Boolean)`, `ModelNotFound(expectedAssetPath: String)`, `ModelLoadError(message: String, cause: Throwable? = null)` | Guarantees UI never crashes when `yolov8n_corn.tflite` is absent. |
| `MainUiState` | `ui` | `modelStatus: ModelAssetStatus`, `isProcessing: Boolean`, `tilingEnabled: Boolean`, `confidenceThreshold: Float`, `iouThreshold: Float`, `previewBitmap: Bitmap?`, `latestDetections: List<DetectionResult>`, `latestMetrics: InferenceMetrics?`, `latestPour: PourRecord?`, `batchSummary: BatchSummary`, `statusMessage: String?` | Single source of truth exposed via `StateFlow<MainUiState>`. |

## 4. API / Interface Contracts

### 4.1 TFLite Model Tensor Contract (`app/src/main/assets/yolov8n_corn.tflite`)

- **Input Tensor `[0]`**:
  - Shape: `[1, 640, 640, 3]` (`DataType.FLOAT32`, NHWC).
  - Color Space & Normalization: RGB channels normalized to `[0.0f, 1.0f]` (`pixel / 255.0f`).
  - Aspect Ratio Handling: Letterbox resized to `640x640` with neutral gray padding (`114 / 255.0f ≈ 0.44705883f`).
- **Output Tensor `[0]`**:
  - Supported Shapes:
    - Transposed (Ultralytics default): `[1, 4 + numClasses, 8400]` -> `[1, 6, 8400]`
    - Non-transposed: `[1, 8400, 4 + numClasses]` -> `[1, 8400, 6]`
  - Feature Vector per Anchor (`6` values): `[cx, cy, w, h, score_good, score_defect]`.
  - Coordinate Scale Auto-Detection: If any parsed `cx`, `cy`, `w`, or `h` exceeds `2.0f`, coordinates are treated as pixel space `[0..640]` and divided by `640.0f`; otherwise treated as normalized `[0..1]`.
  - **NMS Policy**: Exported with `nms=False` so `YoloV8PostProcessor` performs unified NMS across single-frame and SAHI-lite tiled passes.

### 4.2 Kotlin Module Contracts

#### `LetterboxPreprocessor` (`zoya.arimbi.uaskb.ml`)
- `data class LetterboxMeta(val srcWidth: Int, val srcHeight: Int, val targetSize: Int, val scale: Float, val padX: Float, val padY: Float)`
- `fun preprocess(bitmap: Bitmap, targetSize: Int = 640): Pair<ByteBuffer, LetterboxMeta>`
  - Allocates direct `ByteBuffer` (`4 * 1 * targetSize * targetSize * 3` bytes, `ByteOrder.nativeOrder()`).
  - Computes `scale = min(targetSize / srcWidth.toFloat(), targetSize / srcHeight.toFloat())`, `padX = (targetSize - srcWidth * scale) / 2f`, `padY = (targetSize - srcHeight * scale) / 2f`.
- `fun mapBoxToNormalizedOriginal(cx: Float, cy: Float, w: Float, h: Float, meta: LetterboxMeta): BoundingBox?`
  - Converts normalized `[0..1]` letterbox coords back to `[0..640]`, subtracts `padX`/`padY`, divides by `scale`, normalizes by `srcWidth`/`srcHeight`, clamps to `[0f, 1f]`, and returns `null` if box area is `<= 0f`.

#### `TileSplitter` (`zoya.arimbi.uaskb.ml`)
- `data class TileSpec(val leftPx: Int, val topPx: Int, val widthPx: Int, val heightPx: Int, val normOffsetX: Float, val normOffsetY: Float, val normWidthRatio: Float, val normHeightRatio: Float)`
- `fun computeTileSpecs(imageWidth: Int, imageHeight: Int, gridRows: Int = 2, gridCols: Int = 2, overlapRatio: Float = 0.2f, includeFullFrame: Boolean = true): List<TileSpec>`
  - Produces overlapping grid tiles (e.g., `2x2` = 4 tiles, or `3x3` = 9 tiles) plus the full-frame spec `[0, 0, imageWidth, imageHeight]` when `includeFullFrame = true`.
- `fun mapTileBoxToGlobal(localBox: BoundingBox, tile: TileSpec): BoundingBox`
  - `globalLeft = tile.normOffsetX + localBox.left * tile.normWidthRatio` (and analogously for `top`, `right`, `bottom`), clamped to `[0f, 1f]`.

#### `YoloV8PostProcessor` (`zoya.arimbi.uaskb.ml`)
- `fun parseOutput(outputBuffer: FloatArray, shape: IntArray, confThreshold: Float, letterboxMeta: LetterboxMeta): List<DetectionResult>`
  - Supports both `[1, 6, 8400]` and `[1, 8400, 6]` layouts.
  - Selects `argmax` class score across `numClasses` (`0 -> GOOD`, `1 -> DEFECT`), filters `< confThreshold`, and maps boxes via `LetterboxPreprocessor.mapBoxToNormalizedOriginal`.
- `fun applyNms(detections: List<DetectionResult>, iouThreshold: Float = 0.45f, classAgnostic: Boolean = true): List<DetectionResult>`
  - Sorts descending by `confidence`, suppresses overlapping boxes with `IoU > iouThreshold` (class-agnostic by default so a single kernel is not double-counted as both `Good` and `Defect`).

#### `CornTfliteDetector` (`zoya.arimbi.uaskb.ml`)
- `suspend fun initialize(): ModelAssetStatus`
  - Safely opens `assets/yolov8n_corn.tflite` via `AssetManager`; maps file into `MappedByteBuffer` and creates `Interpreter` (`numThreads = 4`). Returns `ModelNotFound` or `ModelLoadError` on failure without throwing.
- `suspend fun detect(bitmap: Bitmap, useTiling: Boolean, confThreshold: Float = 0.35f, iouThreshold: Float = 0.45f): DetectionOutcome`
  - Runs on `Dispatchers.Default` guarded by a `Mutex` (since TFLite `Interpreter` is not thread-safe).
  - If `useTiling == false`: runs single full-frame pass (`tileCount = 1`).
  - If `useTiling == true`: splits via `TileSplitter` (`2x2` + full frame = 5 tiles), runs inference per tile, maps to global `[0..1]` coordinates, and merges via `YoloV8PostProcessor.applyNms(..., classAgnostic = true)`.
- `fun close()` — releases `Interpreter` resources.

#### `BatchQualityEvaluator` (`zoya.arimbi.uaskb.ml`)
- `fun evaluatePour(pourId: Int, detections: List<DetectionResult>, metrics: InferenceMetrics, timestampMs: Long = System.currentTimeMillis(), thresholdPercent: Float = 80.0f): PourRecord`
- `fun summarizeBatch(sessionId: String, pours: List<PourRecord>, thresholdPercent: Float = 80.0f): BatchSummary`

#### `DetectionOverlayView` (`zoya.arimbi.uaskb.ui`)
- Custom `View` overlaid on the preview/result `ImageView`:
  - `fun setDetections(detections: List<DetectionResult>, sourceWidth: Int, sourceHeight: Int)`
  - Computes `FIT_CENTER` content rectangle inside the view bounds and draws `2.5dp` stroked bounding boxes (`#2E7D32` for `GOOD`, `#C62828` for `DEFECT`) with class + percentage confidence pill labels.

### 4.3 Offline ML Pipeline Contracts (`ml/`)

- `ml/train_yolov8n.py`: Trains `yolov8n.pt` on `ml/dataset.yaml` (`nc: 2`, `names: ['Good', 'Defect']`, `imgsz=640`).
- `ml/export_tflite.py`: Loads `best.pt`, exports with `model.export(format="tflite", imgsz=640, nms=False, int8=False)` (float32 default for maximum accuracy & cross-device compatibility), and prints copy instructions to `app/src/main/assets/yolov8n_corn.tflite`.

## 5. Security & Error-Handling Strategy

- **Privacy & Network Boundary**: Zero network calls, zero telemetry, zero `INTERNET` permission, and `android:allowBackup="false"` in `AndroidManifest.xml`. All images remain in volatile app memory.
- **Permissions**: `Manifest.permission.CAMERA` requested at runtime via `ActivityResultContracts.RequestPermission()`. If denied, CameraX preview is disabled with an explanatory banner, while Gallery/Photo Picker (`ActivityResultContracts.PickVisualMedia`) remains fully functional.
- **Missing Model Resilience**: If `app/src/main/assets/yolov8n_corn.tflite` is not present, `CornTfliteDetector.initialize()` returns `ModelAssetStatus.ModelNotFound("yolov8n_corn.tflite")`. The UI displays a non-crashing status card guiding the user to place the exported model in `app/src/main/assets/` and disables inference triggers cleanly.
- **Memory & Numeric Guards**:
  - `BitmapUtils` downsamples oversized gallery/camera bitmaps to a safe max edge (e.g., `1920px`) before tiling to prevent `OutOfMemoryError`.
  - `YoloV8PostProcessor` discards `NaN`/`Infinite` coordinates and degenerate boxes (`width <= 0f || height <= 0f`).
  - `BatchQualityEvaluator` guards against `totalCount == 0` (`goodPercentage = 0f`, `isFeasible = false`).

## 6. Testing & Verification Strategy

- **Unit Test Command** (Windows PowerShell):
  ```powershell
  .\gradlew.bat testDebugUnitTest
  ```
- **Instrumentation Test Command**:
  ```powershell
  .\gradlew.bat connectedDebugAndroidTest
  ```
- **Linter & Debug APK Build Command**:
  ```powershell
  .\gradlew.bat lintDebug assembleDebug
  ```
- **Core Verification Scope**:
  - `YoloV8PostProcessorTest`: Verifies `[1, 6, 8400]` and `[1, 8400, 6]` tensor parsing, normalized vs `[0..640]` pixel box scaling, confidence filtering, and class-agnostic NMS.
  - `LetterboxPreprocessorTest`: Verifies scale/padding math for landscape, portrait, and square images and exact round-trip box mapping.
  - `TileSplitterTest`: Verifies `2x2` / `3x3` overlap tile geometry and global coordinate remapping.
  - `BatchQualityEvaluatorTest`: Verifies `80.0%` feasibility boundary (`79.9%` -> `false`, `80.0%` -> `true`), empty detections (`0` kernels), and multi-pour aggregation.

## 7. Architecture Decision Records (ADRs)

- **ADR-001: Export YOLOv8n with `nms=False` and Run NMS in Kotlin** — Running NMS in `YoloV8PostProcessor` allows seamless merging of detections across overlapping SAHI-lite tiles and the full-frame pass, avoids TFLite custom-op incompatibilities on Android, and enables live UI tuning of confidence/IoU thresholds.
- **ADR-002: Optional SAHI-lite `2x2` Tiling + Full-Frame Pass** — Dense corn kernel pours contain small objects that lose detail when downscaled directly to `640x640`. Overlapping `2x2` tiling preserves small-kernel recall while remaining user-toggleable because it increases inference latency (`~5x` passes).
- **ADR-003: LiteRT (`com.google.ai.edge.litert:litert`) as Primary TFLite Runtime** — LiteRT is Google's maintained successor to `tensorflow-lite` with modern AGP 9.0.1 / `compileSdk 36` / 16KB page-size compatibility, while retaining `Interpreter` API semantics (`org.tensorflow:tensorflow-lite` remains a documented fallback if needed).
- **ADR-004: Non-Crashing `ModelAssetStatus` State Machine** — Because the trained `.tflite` file is user-supplied after running `ml/export_tflite.py`, decoupling model loading into `ModelNotFound` / `ModelLoadError` / `Ready` ensures the app builds, launches, and passes tests out of the box.
- **ADR-005: In-Memory `BatchSummary` in `MainViewModel` for MVP** — Keeps the MVP focused on real-time pour inspection and cumulative batch feasibility (`>= 80%`) without premature Room/SQLite migration overhead; `PourRecord` and `BatchSummary` can be persisted later without changing `ml/` or `ui/` contracts.
