package zoya.arimbi.uaskb.ml

import zoya.arimbi.uaskb.data.model.BoundingBox
import zoya.arimbi.uaskb.data.model.CornClass
import zoya.arimbi.uaskb.data.model.DetectionResult
import kotlin.math.max
import kotlin.math.min

/**
 * Decodes raw YOLOv8n TFLite output tensors ([1, 6, N] or [1, N, 6]) and performs
 * IoU-based Non-Maximum Suppression (NMS).
 */
object YoloV8PostProcessor {

    private const val BOX_COORDS_COUNT = 4

    /**
     * Parses [outputBuffer] according to [shape] and returns detections with confidence >= [confThreshold].
     * Supports both transposed `[1, 4 + numClasses, numAnchors]` and non-transposed `[1, numAnchors, 4 + numClasses]`.
     * Auto-detects whether box coordinates are normalized `[0..1]` or pixel-space `[0..targetSize]`.
     */
    fun parseOutput(
        outputBuffer: FloatArray,
        shape: IntArray,
        confThreshold: Float,
        letterboxMeta: LetterboxMeta
    ): List<DetectionResult> {
        if (shape.size != 3 || shape[0] != 1) return emptyList()

        val dim1 = shape[1]
        val dim2 = shape[2]
        val numClasses = CornClass.entries.size
        val expectedFeatures = BOX_COORDS_COUNT + numClasses

        val isTransposed: Boolean
        val numAnchors: Int
        val numFeatures: Int

        when {
            dim1 == expectedFeatures && dim2 != expectedFeatures -> {
                isTransposed = true
                numFeatures = dim1
                numAnchors = dim2
            }
            dim2 == expectedFeatures && dim1 != expectedFeatures -> {
                isTransposed = false
                numAnchors = dim1
                numFeatures = dim2
            }
            dim1 <= dim2 -> {
                isTransposed = true
                numFeatures = dim1
                numAnchors = dim2
            }
            else -> {
                isTransposed = false
                numAnchors = dim1
                numFeatures = dim2
            }
        }

        if (numFeatures < BOX_COORDS_COUNT + 1 || outputBuffer.size < numFeatures * numAnchors) {
            return emptyList()
        }

        val scaleToNormalized = detectCoordinateScale(
            outputBuffer = outputBuffer,
            isTransposed = isTransposed,
            numAnchors = numAnchors,
            numFeatures = numFeatures,
            targetSize = letterboxMeta.targetSize
        )

        val detections = mutableListOf<DetectionResult>()

        for (anchor in 0 until numAnchors) {
            var bestClassId = -1
            var bestScore = -1.0f

            val classCount = min(numClasses, numFeatures - BOX_COORDS_COUNT)
            for (c in 0 until classCount) {
                val score = readValue(
                    outputBuffer,
                    isTransposed,
                    numAnchors,
                    numFeatures,
                    anchor,
                    BOX_COORDS_COUNT + c
                )
                if (!score.isNaN() && score > bestScore) {
                    bestScore = score
                    bestClassId = c
                }
            }

            if (bestClassId < 0 || bestScore < confThreshold || bestScore <= 0.0f) continue
            val cornClass = CornClass.fromClassId(bestClassId) ?: continue
            val clampedConf = bestScore.coerceAtMost(1.0f)

            val cx = readValue(outputBuffer, isTransposed, numAnchors, numFeatures, anchor, 0) * scaleToNormalized
            val cy = readValue(outputBuffer, isTransposed, numAnchors, numFeatures, anchor, 1) * scaleToNormalized
            val w = readValue(outputBuffer, isTransposed, numAnchors, numFeatures, anchor, 2) * scaleToNormalized
            val h = readValue(outputBuffer, isTransposed, numAnchors, numFeatures, anchor, 3) * scaleToNormalized

            val mappedBox = LetterboxPreprocessor.mapBoxToNormalizedOriginal(cx, cy, w, h, letterboxMeta)
                ?: continue

            detections.add(
                DetectionResult(
                    box = mappedBox,
                    cornClass = cornClass,
                    confidence = clampedConf
                )
            )
        }

        return detections
    }

    /**
     * Suppresses overlapping detections using greedy IoU NMS sorted by descending confidence.
     */
    fun applyNms(
        detections: List<DetectionResult>,
        iouThreshold: Float = 0.45f,
        classAgnostic: Boolean = true
    ): List<DetectionResult> {
        if (detections.size <= 1) return detections

        val sorted = detections.sortedByDescending { it.confidence }
        val kept = mutableListOf<DetectionResult>()

        for (candidate in sorted) {
            var suppressed = false
            for (existing in kept) {
                if (!classAgnostic && existing.cornClass != candidate.cornClass) continue
                if (computeIoU(existing.box, candidate.box) > iouThreshold) {
                    suppressed = true
                    break
                }
            }
            if (!suppressed) {
                kept.add(candidate)
            }
        }
        return kept
    }

    fun computeIoU(a: BoundingBox, b: BoundingBox): Float {
        val interLeft = max(a.left, b.left)
        val interTop = max(a.top, b.top)
        val interRight = min(a.right, b.right)
        val interBottom = min(a.bottom, b.bottom)

        if (interRight <= interLeft || interBottom <= interTop) return 0.0f
        val intersection = (interRight - interLeft) * (interBottom - interTop)
        val union = a.area + b.area - intersection
        return if (union <= 0.0f) 0.0f else (intersection / union).coerceIn(0.0f, 1.0f)
    }

    private fun readValue(
        buffer: FloatArray,
        isTransposed: Boolean,
        numAnchors: Int,
        numFeatures: Int,
        anchor: Int,
        feature: Int
    ): Float {
        val idx = if (isTransposed) {
            feature * numAnchors + anchor
        } else {
            anchor * numFeatures + feature
        }
        return buffer[idx]
    }

    private fun detectCoordinateScale(
        outputBuffer: FloatArray,
        isTransposed: Boolean,
        numAnchors: Int,
        numFeatures: Int,
        targetSize: Int
    ): Float {
        val sampleCount = min(numAnchors, 256)
        for (anchor in 0 until sampleCount) {
            for (coord in 0 until BOX_COORDS_COUNT) {
                val value = readValue(outputBuffer, isTransposed, numAnchors, numFeatures, anchor, coord)
                if (!value.isNaN() && value > 2.0f) {
                    return 1.0f / targetSize.toFloat()
                }
            }
        }
        return 1.0f
    }
}
