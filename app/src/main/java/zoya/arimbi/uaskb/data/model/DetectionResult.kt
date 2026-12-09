package zoya.arimbi.uaskb.data.model

/**
 * Single corn kernel detection output after post-processing and NMS.
 */
data class DetectionResult(
    val box: BoundingBox,
    val cornClass: CornClass,
    val confidence: Float
) {
    init {
        require(!confidence.isNaN() && confidence > 0.0f && confidence <= 1.0f) {
            "confidence must be in (0.0, 1.0], got $confidence"
        }
    }
}
