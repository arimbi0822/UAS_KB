package zoya.arimbi.uaskb.ui

import android.graphics.Bitmap
import zoya.arimbi.uaskb.data.model.BatchSummary
import zoya.arimbi.uaskb.data.model.DetectionResult
import zoya.arimbi.uaskb.data.model.InferenceMetrics
import zoya.arimbi.uaskb.data.model.PourRecord
import zoya.arimbi.uaskb.ml.CornTfliteDetector
import zoya.arimbi.uaskb.ml.ModelAssetStatus

/**
 * Immutable UI state contract for [MainActivity] exposed via [MainViewModel.uiState].
 */
data class MainUiState(
    val modelStatus: ModelAssetStatus = ModelAssetStatus.ModelNotFound(
        CornTfliteDetector.DEFAULT_MODEL_ASSET_PATH
    ),
    val isProcessing: Boolean = false,
    val tilingEnabled: Boolean = false,
    val confidenceThreshold: Float = DEFAULT_CONFIDENCE_THRESHOLD,
    val iouThreshold: Float = DEFAULT_IOU_THRESHOLD,
    val previewBitmap: Bitmap? = null,
    val latestDetections: List<DetectionResult> = emptyList(),
    val latestMetrics: InferenceMetrics? = null,
    val latestPour: PourRecord? = null,
    val batchSummary: BatchSummary = BatchSummary.empty(),
    val statusMessage: String? = null
) {
    val isModelReady: Boolean
        get() = modelStatus is ModelAssetStatus.Ready

    val canAddToBatch: Boolean
        get() = latestPour != null && !isProcessing

    companion object {
        const val DEFAULT_CONFIDENCE_THRESHOLD = 0.35f
        const val DEFAULT_IOU_THRESHOLD = 0.45f
    }
}
