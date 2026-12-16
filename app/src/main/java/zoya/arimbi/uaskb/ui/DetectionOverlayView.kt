package zoya.arimbi.uaskb.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.util.TypedValue
import android.view.View
import zoya.arimbi.uaskb.R
import zoya.arimbi.uaskb.data.model.CornClass
import zoya.arimbi.uaskb.data.model.DetectionResult
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Transparent overlay rendering [DetectionResult] bounding boxes and class + confidence
 * pill labels aligned with an underlying `ImageView` using `FIT_CENTER` projection.
 */
class DetectionOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    private val density = resources.displayMetrics.density
    private val cornerRadiusPx = 4f * density
    private val pillRadiusPx = 4f * density
    private val pillPadHPx = 6f * density
    private val pillPadVPx = 3f * density

    private val goodColor = CornClass.GOOD.colorHex.toInt()
    private val defectColor = CornClass.DEFECT.colorHex.toInt()

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.5f * density
    }

    private val pillBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val labelTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_SP,
            11f,
            resources.displayMetrics
        )
        isFakeBoldText = true
    }

    private val boxRect = RectF()
    private val pillRect = RectF()

    private var detections: List<DetectionResult> = emptyList()
    private var sourceWidth: Int = 0
    private var sourceHeight: Int = 0

    fun setDetections(
        detections: List<DetectionResult>,
        sourceWidth: Int,
        sourceHeight: Int
    ) {
        this.detections = detections
        this.sourceWidth = sourceWidth
        this.sourceHeight = sourceHeight
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (detections.isEmpty() || sourceWidth <= 0 || sourceHeight <= 0) return
        if (width <= 0 || height <= 0) return

        val scale = min(
            width.toFloat() / sourceWidth.toFloat(),
            height.toFloat() / sourceHeight.toFloat()
        )
        val drawnWidth = sourceWidth * scale
        val drawnHeight = sourceHeight * scale
        val offsetX = (width - drawnWidth) / 2f
        val offsetY = (height - drawnHeight) / 2f

        val isDense = detections.size > 15
        boxPaint.strokeWidth = (if (isDense) 1.75f else 2.5f) * density
        labelTextPaint.textSize = TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_SP,
            if (isDense) 7.5f else 10f,
            resources.displayMetrics
        )
        val fm = labelTextPaint.fontMetrics
        val textHeight = fm.descent - fm.ascent

        for (det in detections) {
            val color = when (det.cornClass) {
                CornClass.GOOD -> goodColor
                CornClass.DEFECT -> defectColor
            }
            boxPaint.color = color
            pillBgPaint.color = color

            val left = offsetX + det.box.left * drawnWidth
            val top = offsetY + det.box.top * drawnHeight
            val right = offsetX + det.box.right * drawnWidth
            val bottom = offsetY + det.box.bottom * drawnHeight

            boxRect.set(left, top, right, bottom)
            canvas.drawRoundRect(boxRect, cornerRadiusPx, cornerRadiusPx, boxPaint)

            val pct = (det.confidence * 100f).roundToInt().coerceIn(0, 100)
            val label = if (isDense) {
                val shortCode = if (det.cornClass == CornClass.GOOD) "L" else "TL"
                "$shortCode $pct%"
            } else {
                val classLabel = when (det.cornClass) {
                    CornClass.GOOD -> context.getString(R.string.label_box_good)
                    CornClass.DEFECT -> context.getString(R.string.label_box_defect)
                }
                "$classLabel $pct%"
            }
            val textWidth = labelTextPaint.measureText(label)

            val pillWidth = textWidth + 2f * pillPadHPx
            val pillHeight = textHeight + 2f * pillPadVPx

            val pillLeft = left.coerceIn(0f, (width - pillWidth).coerceAtLeast(0f))
            val preferredTop = top - pillHeight
            val pillTop = if (preferredTop >= 0f) {
                preferredTop
            } else {
                top.coerceAtMost((height - pillHeight).coerceAtLeast(0f))
            }

            pillRect.set(pillLeft, pillTop, pillLeft + pillWidth, pillTop + pillHeight)
            canvas.drawRoundRect(pillRect, pillRadiusPx, pillRadiusPx, pillBgPaint)

            val textX = pillLeft + pillPadHPx
            val textY = pillTop + pillPadVPx - fm.ascent
            canvas.drawText(label, textX, textY, labelTextPaint)
        }
    }
}
