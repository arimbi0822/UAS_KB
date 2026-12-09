package zoya.arimbi.uaskb.data.model

/**
 * Timing and tiling metadata for a single inference run.
 */
data class InferenceMetrics(
    val preprocessMs: Long,
    val inferenceMs: Long,
    val postprocessMs: Long,
    val totalMs: Long,
    val tileCount: Int,
    val usedTiling: Boolean
) {
    init {
        require(preprocessMs >= 0L) { "preprocessMs must be >= 0" }
        require(inferenceMs >= 0L) { "inferenceMs must be >= 0" }
        require(postprocessMs >= 0L) { "postprocessMs must be >= 0" }
        require(totalMs >= 0L) { "totalMs must be >= 0" }
        require(tileCount >= 1) { "tileCount must be >= 1" }
    }
}
