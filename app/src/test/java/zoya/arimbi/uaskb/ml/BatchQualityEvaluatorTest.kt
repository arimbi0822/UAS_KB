package zoya.arimbi.uaskb.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import zoya.arimbi.uaskb.data.model.BoundingBox
import zoya.arimbi.uaskb.data.model.CornClass
import zoya.arimbi.uaskb.data.model.DetectionResult
import zoya.arimbi.uaskb.data.model.InferenceMetrics

class BatchQualityEvaluatorTest {

    private val dummyMetrics = InferenceMetrics(
        preprocessMs = 10L,
        inferenceMs = 40L,
        postprocessMs = 5L,
        totalMs = 55L,
        tileCount = 1,
        usedTiling = false
    )

    private fun makeDetections(good: Int, defect: Int): List<DetectionResult> {
        val box = BoundingBox(0.1f, 0.1f, 0.2f, 0.2f)
        return List(good) { DetectionResult(box, CornClass.GOOD, 0.9f) } +
            List(defect) { DetectionResult(box, CornClass.DEFECT, 0.85f) }
    }

    @Test
    fun `evaluatePour marks 0 detections as not feasible`() {
        val pour = BatchQualityEvaluator.evaluatePour(
            pourId = 1,
            detections = emptyList(),
            metrics = dummyMetrics,
            timestampMs = 1000L
        )

        assertEquals(0, pour.totalCount)
        assertEquals(0.0f, pour.goodPercentage, 1e-4f)
        assertFalse(pour.isFeasible)
    }

    @Test
    fun `evaluatePour enforces exact 80 percent feasibility boundary`() {
        // 80 Good + 20 Defect = 80.0% -> Feasible
        val feasiblePour = BatchQualityEvaluator.evaluatePour(
            pourId = 1,
            detections = makeDetections(80, 20),
            metrics = dummyMetrics
        )
        assertEquals(100, feasiblePour.totalCount)
        assertEquals(80.0f, feasiblePour.goodPercentage, 1e-4f)
        assertTrue(feasiblePour.isFeasible)

        // 79 Good + 21 Defect = 79.0% -> Not feasible
        val notFeasiblePour = BatchQualityEvaluator.evaluatePour(
            pourId = 2,
            detections = makeDetections(79, 21),
            metrics = dummyMetrics
        )
        assertEquals(100, notFeasiblePour.totalCount)
        assertEquals(79.0f, notFeasiblePour.goodPercentage, 1e-4f)
        assertFalse(notFeasiblePour.isFeasible)
    }

    @Test
    fun `summarizeBatch aggregates multiple pours into cumulative feasibility`() {
        val pour1 = BatchQualityEvaluator.evaluatePour(1, makeDetections(9, 1), dummyMetrics) // 90%
        val pour2 = BatchQualityEvaluator.evaluatePour(2, makeDetections(7, 3), dummyMetrics) // 70%
        // Combined: 16 Good, 4 Defect => 80.0% => Feasible
        val summary = BatchQualityEvaluator.summarizeBatch("session-1", listOf(pour1, pour2))

        assertEquals(2, summary.pours.size)
        assertEquals(16, summary.totalGood)
        assertEquals(4, summary.totalDefect)
        assertEquals(20, summary.totalKernels)
        assertEquals(80.0f, summary.goodPercentage, 1e-4f)
        assertTrue(summary.isFeasible)
    }
}
