package zoya.arimbi.uaskb.ml

import zoya.arimbi.uaskb.data.model.BatchSummary
import zoya.arimbi.uaskb.data.model.CornClass
import zoya.arimbi.uaskb.data.model.DetectionResult
import zoya.arimbi.uaskb.data.model.InferenceMetrics
import zoya.arimbi.uaskb.data.model.PourRecord

/**
 * Computes per-pour and cumulative multi-pour batch quality feasibility
 * using the configured threshold (default >= 80.0% Good kernels).
 */
object BatchQualityEvaluator {

    fun evaluatePour(
        pourId: Int,
        detections: List<DetectionResult>,
        metrics: InferenceMetrics,
        timestampMs: Long = System.currentTimeMillis(),
        thresholdPercent: Float = BatchSummary.DEFAULT_FEASIBILITY_THRESHOLD
    ): PourRecord {
        val goodCount = detections.count { it.cornClass == CornClass.GOOD }
        val defectCount = detections.count { it.cornClass == CornClass.DEFECT }
        val totalCount = goodCount + defectCount
        val goodPercentage = if (totalCount == 0) 0.0f else (goodCount * 100.0f) / totalCount.toFloat()
        val isFeasible = totalCount > 0 && goodPercentage >= thresholdPercent

        return PourRecord(
            pourId = pourId,
            timestampMs = timestampMs,
            goodCount = goodCount,
            defectCount = defectCount,
            totalCount = totalCount,
            goodPercentage = goodPercentage,
            isFeasible = isFeasible,
            detections = detections,
            metrics = metrics
        )
    }

    fun summarizeBatch(
        sessionId: String,
        pours: List<PourRecord>,
        thresholdPercent: Float = BatchSummary.DEFAULT_FEASIBILITY_THRESHOLD
    ): BatchSummary {
        val totalGood = pours.sumOf { it.goodCount }
        val totalDefect = pours.sumOf { it.defectCount }
        val totalKernels = totalGood + totalDefect
        val goodPercentage = if (totalKernels == 0) 0.0f else (totalGood * 100.0f) / totalKernels.toFloat()
        val isFeasible = totalKernels > 0 && goodPercentage >= thresholdPercent

        return BatchSummary(
            sessionId = sessionId,
            pours = pours,
            totalGood = totalGood,
            totalDefect = totalDefect,
            totalKernels = totalKernels,
            goodPercentage = goodPercentage,
            isFeasible = isFeasible,
            feasibilityThreshold = thresholdPercent
        )
    }
}
