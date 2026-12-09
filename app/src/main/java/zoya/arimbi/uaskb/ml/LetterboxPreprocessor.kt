package zoya.arimbi.uaskb.ml

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Rect
import zoya.arimbi.uaskb.data.model.BoundingBox
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Metadata describing how an image of size [srcWidth] x [srcHeight] was letterboxed
 * into a square tensor of size [targetSize] x [targetSize].
 */
data class LetterboxMeta(
    val srcWidth: Int,
    val srcHeight: Int,
    val targetSize: Int,
    val scale: Float,
    val padX: Float,
    val padY: Float
) {
    init {
        require(srcWidth > 0 && srcHeight > 0) { "Source dimensions must be > 0" }
        require(targetSize > 0) { "targetSize must be > 0" }
        require(scale > 0f) { "scale must be > 0" }
    }
}

/**
 * Performs aspect-ratio-preserving letterbox resizing into NHWC float32 [1, targetSize, targetSize, 3]
 * and maps detected bounding boxes back into normalized [0.0f, 1.0f] source coordinates.
 */
object LetterboxPreprocessor {

    private const val LETTERBOX_GRAY_BYTE = 114

    fun computeLetterboxMeta(
        srcWidth: Int,
        srcHeight: Int,
        targetSize: Int = 640
    ): LetterboxMeta {
        require(srcWidth > 0 && srcHeight > 0) { "Source dimensions must be > 0" }
        require(targetSize > 0) { "targetSize must be > 0" }

        val scale = min(
            targetSize.toFloat() / srcWidth.toFloat(),
            targetSize.toFloat() / srcHeight.toFloat()
        )
        val scaledWidth = srcWidth * scale
        val scaledHeight = srcHeight * scale
        val padX = (targetSize - scaledWidth) / 2.0f
        val padY = (targetSize - scaledHeight) / 2.0f

        return LetterboxMeta(
            srcWidth = srcWidth,
            srcHeight = srcHeight,
            targetSize = targetSize,
            scale = scale,
            padX = padX,
            padY = padY
        )
    }

    /**
     * Resizes [bitmap] with letterbox padding (RGB 114,114,114) and writes normalized [0.0f, 1.0f]
     * RGB floats into a direct [ByteBuffer] in NHWC order.
     */
    fun preprocess(bitmap: Bitmap, targetSize: Int = 640): Pair<ByteBuffer, LetterboxMeta> {
        val meta = computeLetterboxMeta(bitmap.width, bitmap.height, targetSize)

        val letterboxed = Bitmap.createBitmap(targetSize, targetSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(letterboxed)
        canvas.drawColor(Color.rgb(LETTERBOX_GRAY_BYTE, LETTERBOX_GRAY_BYTE, LETTERBOX_GRAY_BYTE))

        val destLeft = meta.padX.roundToInt()
        val destTop = meta.padY.roundToInt()
        val destRight = (meta.padX + bitmap.width * meta.scale).roundToInt()
        val destBottom = (meta.padY + bitmap.height * meta.scale).roundToInt()

        val srcRect = Rect(0, 0, bitmap.width, bitmap.height)
        val dstRect = Rect(destLeft, destTop, destRight, destBottom)
        canvas.drawBitmap(bitmap, srcRect, dstRect, null)

        val pixelCount = targetSize * targetSize
        val pixels = IntArray(pixelCount)
        letterboxed.getPixels(pixels, 0, targetSize, 0, 0, targetSize, targetSize)
        letterboxed.recycle()

        val buffer = ByteBuffer.allocateDirect(4 * pixelCount * 3).apply {
            order(ByteOrder.nativeOrder())
        }

        for (i in 0 until pixelCount) {
            val px = pixels[i]
            buffer.putFloat(((px shr 16) and 0xFF) / 255.0f)
            buffer.putFloat(((px shr 8) and 0xFF) / 255.0f)
            buffer.putFloat((px and 0xFF) / 255.0f)
        }
        buffer.rewind()
        return buffer to meta
    }

    /**
     * Maps normalized [0.0f, 1.0f] letterbox center-format coordinates (cx, cy, w, h)
     * back to normalized [0.0f, 1.0f] coordinates in the original source image.
     */
    fun mapBoxToNormalizedOriginal(
        cx: Float,
        cy: Float,
        w: Float,
        h: Float,
        meta: LetterboxMeta
    ): BoundingBox? {
        if (!cx.isFinite() || !cy.isFinite() || !w.isFinite() || !h.isFinite()) return null
        if (w <= 0f || h <= 0f) return null

        val boxLeftTensor = (cx - w / 2.0f) * meta.targetSize
        val boxTopTensor = (cy - h / 2.0f) * meta.targetSize
        val boxRightTensor = (cx + w / 2.0f) * meta.targetSize
        val boxBottomTensor = (cy + h / 2.0f) * meta.targetSize

        val origLeft = (boxLeftTensor - meta.padX) / (meta.scale * meta.srcWidth)
        val origTop = (boxTopTensor - meta.padY) / (meta.scale * meta.srcHeight)
        val origRight = (boxRightTensor - meta.padX) / (meta.scale * meta.srcWidth)
        val origBottom = (boxBottomTensor - meta.padY) / (meta.scale * meta.srcHeight)

        return BoundingBox.createClampedOrNull(origLeft, origTop, origRight, origBottom)
    }
}
