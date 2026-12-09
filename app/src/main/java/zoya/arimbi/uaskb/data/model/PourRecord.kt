package zoya.arimbi.uaskb.data.model

/**
 * Evaluation summary for a single captured or imported pour image.
 */
data class PourRecord(
    val pourId: Int,
    val timestampMs: Long,
    val goodCount: Int,
    val defectCount: Int,
    val totalCount: Int,
    val goodPercentage: Float,
    val isFeasible: Boolean,
    val detections: List<DetectionResult>,
    val metrics: InferenceMetrics
) {
    init {
        require(goodCount >= 0 && defectCount >= 0) { "Counts must be non-negative" }
        require(totalCount == goodCount + defectCount) {
            "totalCount ($totalCount) must equal goodCount ($goodCount) + defectCount ($defectCount)"
        }
    }
}
