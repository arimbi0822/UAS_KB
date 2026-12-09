package zoya.arimbi.uaskb.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import zoya.arimbi.uaskb.data.model.BoundingBox
import zoya.arimbi.uaskb.data.model.CornClass
import zoya.arimbi.uaskb.data.model.DetectionResult

class YoloV8PostProcessorTest {

    @Test
    fun `parseOutput decodes transposed 1x6xN tensor with normalized coordinates`() {
        val meta = LetterboxPreprocessor.computeLetterboxMeta(640, 640, 640)
        val numAnchors = 3
        // Shape [1, 6, 3]: feature-major
        val buffer = FloatArray(6 * numAnchors)
        // Anchor 0: Good at center (0.5, 0.5, 0.2, 0.2), score Good=0.90, Defect=0.05
        buffer[0 * numAnchors + 0] = 0.5f
        buffer[1 * numAnchors + 0] = 0.5f
        buffer[2 * numAnchors + 0] = 0.2f
        buffer[3 * numAnchors + 0] = 0.2f
        buffer[4 * numAnchors + 0] = 0.90f
        buffer[5 * numAnchors + 0] = 0.05f

        // Anchor 1: Defect at (0.2, 0.2, 0.1, 0.1), score Good=0.10, Defect=0.80
        buffer[0 * numAnchors + 1] = 0.2f
        buffer[1 * numAnchors + 1] = 0.2f
        buffer[2 * numAnchors + 1] = 0.1f
        buffer[3 * numAnchors + 1] = 0.1f
        buffer[4 * numAnchors + 1] = 0.10f
        buffer[5 * numAnchors + 1] = 0.80f

        // Anchor 2: Below threshold (0.20)
        buffer[0 * numAnchors + 2] = 0.8f
        buffer[1 * numAnchors + 2] = 0.8f
        buffer[2 * numAnchors + 2] = 0.1f
        buffer[3 * numAnchors + 2] = 0.1f
        buffer[4 * numAnchors + 2] = 0.20f
        buffer[5 * numAnchors + 2] = 0.10f

        val results = YoloV8PostProcessor.parseOutput(
            outputBuffer = buffer,
            shape = intArrayOf(1, 6, numAnchors),
            confThreshold = 0.35f,
            letterboxMeta = meta
        )

        assertEquals(2, results.size)
        assertEquals(CornClass.GOOD, results[0].cornClass)
        assertEquals(0.90f, results[0].confidence, 1e-4f)
        assertEquals(0.4f, results[0].box.left, 1e-4f)
        assertEquals(0.6f, results[0].box.right, 1e-4f)

        assertEquals(CornClass.DEFECT, results[1].cornClass)
        assertEquals(0.80f, results[1].confidence, 1e-4f)
    }

    @Test
    fun `parseOutput decodes non-transposed 1xNx6 tensor with pixel coordinates`() {
        val meta = LetterboxPreprocessor.computeLetterboxMeta(640, 640, 640)
        val numAnchors = 2
        // Shape [1, 2, 6]: anchor-major, pixel space [0..640]
        val buffer = floatArrayOf(
            320f, 320f, 128f, 128f, 0.85f, 0.10f,
            160f, 160f, 64f, 64f, 0.05f, 0.75f
        )

        val results = YoloV8PostProcessor.parseOutput(
            outputBuffer = buffer,
            shape = intArrayOf(1, numAnchors, 6),
            confThreshold = 0.35f,
            letterboxMeta = meta
        )

        assertEquals(2, results.size)
        assertEquals(CornClass.GOOD, results[0].cornClass)
        assertEquals(0.4f, results[0].box.left, 1e-4f)
        assertEquals(0.6f, results[0].box.right, 1e-4f)
        assertEquals(CornClass.DEFECT, results[1].cornClass)
    }

    @Test
    fun `applyNms suppresses overlapping lower-confidence detections across classes`() {
        val high = DetectionResult(
            box = BoundingBox(0.1f, 0.1f, 0.3f, 0.3f),
            cornClass = CornClass.GOOD,
            confidence = 0.92f
        )
        val overlappingLow = DetectionResult(
            box = BoundingBox(0.11f, 0.11f, 0.29f, 0.29f),
            cornClass = CornClass.DEFECT,
            confidence = 0.65f
        )
        val separate = DetectionResult(
            box = BoundingBox(0.6f, 0.6f, 0.8f, 0.8f),
            cornClass = CornClass.DEFECT,
            confidence = 0.78f
        )

        val kept = YoloV8PostProcessor.applyNms(
            detections = listOf(overlappingLow, separate, high),
            iouThreshold = 0.45f,
            classAgnostic = true
        )

        assertEquals(2, kept.size)
        assertTrue(kept.contains(high))
        assertTrue(kept.contains(separate))
    }
}
