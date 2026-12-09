package zoya.arimbi.uaskb.data.model

/**
 * Normalized [0.0f, 1.0f] bounding box coordinates relative to the original image dimensions.
 */
data class BoundingBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
) {
    init {
        require(left in 0.0f..1.0f) { "left must be in [0.0, 1.0], got $left" }
        require(top in 0.0f..1.0f) { "top must be in [0.0, 1.0], got $top" }
        require(right in 0.0f..1.0f) { "right must be in [0.0, 1.0], got $right" }
        require(bottom in 0.0f..1.0f) { "bottom must be in [0.0, 1.0], got $bottom" }
        require(left < right) { "left ($left) must be less than right ($right)" }
        require(top < bottom) { "top ($top) must be less than bottom ($bottom)" }
    }

    val width: Float get() = right - left
    val height: Float get() = bottom - top
    val area: Float get() = width * height

    companion object {
        /**
         * Creates a clamped [BoundingBox] or returns null if the resulting box is degenerate or NaN.
         */
        fun createClampedOrNull(
            left: Float,
            top: Float,
            right: Float,
            bottom: Float
        ): BoundingBox? {
            if (left.isNaN() || top.isNaN() || right.isNaN() || bottom.isNaN()) return null
            val clampedLeft = left.coerceIn(0.0f, 1.0f)
            val clampedTop = top.coerceIn(0.0f, 1.0f)
            val clampedRight = right.coerceIn(0.0f, 1.0f)
            val clampedBottom = bottom.coerceIn(0.0f, 1.0f)
            if (clampedLeft >= clampedRight || clampedTop >= clampedBottom) return null
            return BoundingBox(clampedLeft, clampedTop, clampedRight, clampedBottom)
        }
    }
}
