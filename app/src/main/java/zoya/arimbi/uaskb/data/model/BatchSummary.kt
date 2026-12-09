package zoya.arimbi.uaskb.data.model

/**
 * Cumulative quality summary across one or more pours in a batch session.
 */
data class BatchSummary(
    val sessionId: String,
    val pours: List<PourRecord>,
    val totalGood: Int,
    val totalDefect: Int,
    val totalKernels: Int,
    val goodPercentage: Float,
    val isFeasible: Boolean,
    val feasibilityThreshold: Float = DEFAULT_FEASIBILITY_THRESHOLD
) {
    init {
        require(totalGood >= 0 && totalDefect >= 0) { "Totals must be non-negative" }
        require(totalKernels == totalGood + totalDefect) {
            "totalKernels ($totalKernels) must equal totalGood ($totalGood) + totalDefect ($totalDefect)"
        }
    }

    companion object {
        const val DEFAULT_FEASIBILITY_THRESHOLD: Float = 80.0f

        fun empty(
            sessionId: String = "default",
            feasibilityThreshold: Float = DEFAULT_FEASIBILITY_THRESHOLD
        ): BatchSummary = BatchSummary(
            sessionId = sessionId,
            pours = emptyList(),
            totalGood = 0,
            totalDefect = 0,
            totalKernels = 0,
            goodPercentage = 0.0f,
            isFeasible = false,
            feasibilityThreshold = feasibilityThreshold
        )
    }
}
