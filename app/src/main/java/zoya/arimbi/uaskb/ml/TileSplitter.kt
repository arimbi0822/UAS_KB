package zoya.arimbi.uaskb.ml

import zoya.arimbi.uaskb.data.model.BoundingBox
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min

/**
 * Defines a rectangular crop tile in pixel coordinates and its normalized mapping
 * back to the full source image [0.0f, 1.0f].
 */
data class TileSpec(
    val leftPx: Int,
    val topPx: Int,
    val widthPx: Int,
    val heightPx: Int,
    val normOffsetX: Float,
    val normOffsetY: Float,
    val normWidthRatio: Float,
    val normHeightRatio: Float
) {
    init {
        require(leftPx >= 0 && topPx >= 0) { "Tile origin must be >= 0" }
        require(widthPx > 0 && heightPx > 0) { "Tile dimensions must be > 0" }
        require(normWidthRatio > 0f && normHeightRatio > 0f) { "Normalized ratios must be > 0" }
    }
}

/**
 * SAHI-inspired overlapping grid splitter for detecting small corn kernels
 * when an entire batch is poured into a single frame.
 */
object TileSplitter {

    fun computeTileSpecs(
        imageWidth: Int,
        imageHeight: Int,
        gridRows: Int = 2,
        gridCols: Int = 2,
        overlapRatio: Float = 0.2f,
        includeFullFrame: Boolean = true
    ): List<TileSpec> {
        require(imageWidth > 0 && imageHeight > 0) { "Image dimensions must be > 0" }
        require(gridRows >= 1 && gridCols >= 1) { "Grid rows/cols must be >= 1" }
        require(overlapRatio in 0.0f..0.49f) { "overlapRatio must be in [0.0, 0.49]" }

        val specs = mutableListOf<TileSpec>()

        if (gridRows == 1 && gridCols == 1) {
            specs.add(
                TileSpec(
                    leftPx = 0,
                    topPx = 0,
                    widthPx = imageWidth,
                    heightPx = imageHeight,
                    normOffsetX = 0f,
                    normOffsetY = 0f,
                    normWidthRatio = 1f,
                    normHeightRatio = 1f
                )
            )
            return specs
        }

        val tileWidth = ceil(imageWidth.toFloat() / (gridCols - overlapRatio * (gridCols - 1))).toInt()
            .coerceIn(1, imageWidth)
        val tileHeight = ceil(imageHeight.toFloat() / (gridRows - overlapRatio * (gridRows - 1))).toInt()
            .coerceIn(1, imageHeight)

        val stepX = if (gridCols > 1) {
            (imageWidth - tileWidth).toFloat() / (gridCols - 1)
        } else 0f
        val stepY = if (gridRows > 1) {
            (imageHeight - tileHeight).toFloat() / (gridRows - 1)
        } else 0f

        for (r in 0 until gridRows) {
            val top = if (r == gridRows - 1 && gridRows > 1) {
                max(0, imageHeight - tileHeight)
            } else {
                min((r * stepY).toInt(), max(0, imageHeight - tileHeight))
            }
            val actualHeight = min(tileHeight, imageHeight - top)

            for (c in 0 until gridCols) {
                val left = if (c == gridCols - 1 && gridCols > 1) {
                    max(0, imageWidth - tileWidth)
                } else {
                    min((c * stepX).toInt(), max(0, imageWidth - tileWidth))
                }
                val actualWidth = min(tileWidth, imageWidth - left)

                specs.add(
                    TileSpec(
                        leftPx = left,
                        topPx = top,
                        widthPx = actualWidth,
                        heightPx = actualHeight,
                        normOffsetX = left.toFloat() / imageWidth.toFloat(),
                        normOffsetY = top.toFloat() / imageHeight.toFloat(),
                        normWidthRatio = actualWidth.toFloat() / imageWidth.toFloat(),
                        normHeightRatio = actualHeight.toFloat() / imageHeight.toFloat()
                    )
                )
            }
        }

        if (includeFullFrame) {
            specs.add(
                TileSpec(
                    leftPx = 0,
                    topPx = 0,
                    widthPx = imageWidth,
                    heightPx = imageHeight,
                    normOffsetX = 0f,
                    normOffsetY = 0f,
                    normWidthRatio = 1f,
                    normHeightRatio = 1f
                )
            )
        }

        return specs
    }

    /**
     * Maps a normalized [0.0f, 1.0f] bounding box detected within [tile]
     * back to global [0.0f, 1.0f] coordinates of the full source image.
     */
    fun mapTileBoxToGlobal(localBox: BoundingBox, tile: TileSpec): BoundingBox? {
        val globalLeft = tile.normOffsetX + localBox.left * tile.normWidthRatio
        val globalTop = tile.normOffsetY + localBox.top * tile.normHeightRatio
        val globalRight = tile.normOffsetX + localBox.right * tile.normWidthRatio
        val globalBottom = tile.normOffsetY + localBox.bottom * tile.normHeightRatio

        return BoundingBox.createClampedOrNull(globalLeft, globalTop, globalRight, globalBottom)
    }
}
