package zoya.arimbi.uaskb.ml

/**
 * Represents the load state of `app/src/main/assets/yolov8n_corn.tflite`.
 * Ensures the UI never crashes when the trained model asset has not been added yet.
 */
sealed interface ModelAssetStatus {
    data class Ready(
        val assetPath: String,
        val inputWidth: Int,
        val inputHeight: Int,
        val isTransposedOutput: Boolean
    ) : ModelAssetStatus

    data class ModelNotFound(
        val expectedAssetPath: String
    ) : ModelAssetStatus

    data class ModelLoadError(
        val message: String,
        val cause: Throwable? = null
    ) : ModelAssetStatus
}
