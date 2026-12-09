package zoya.arimbi.uaskb.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import zoya.arimbi.uaskb.data.model.BoundingBox

class TileSplitterTest {

    @Test
    fun `computeTileSpecs generates 4 overlapping tiles plus 1 full frame for 2x2`() {
        val specs = TileSplitter.computeTileSpecs(
            imageWidth = 1000,
            imageHeight = 1000,
            gridRows = 2,
            gridCols = 2,
            overlapRatio = 0.2f,
            includeFullFrame = true
        )

        assertEquals(5, specs.size)
        // Last spec is full frame
        val full = specs.last()
        assertEquals(0, full.leftPx)
        assertEquals(0, full.topPx)
        assertEquals(1000, full.widthPx)
        assertEquals(1000, full.heightPx)

        // Tiles cover edges completely
        assertEquals(0, specs[0].leftPx)
        assertEquals(1000, specs[1].leftPx + specs[1].widthPx)
        assertEquals(1000, specs[2].topPx + specs[2].heightPx)
        assertTrue(specs[0].widthPx > 500)
    }

    @Test
    fun `mapTileBoxToGlobal maps bottom-right tile coordinates to global space`() {
        val tile = TileSpec(
            leftPx = 400,
            topPx = 400,
            widthPx = 600,
            heightPx = 600,
            normOffsetX = 0.4f,
            normOffsetY = 0.4f,
            normWidthRatio = 0.6f,
            normHeightRatio = 0.6f
        )
        val localBox = BoundingBox(0.0f, 0.0f, 0.5f, 0.5f)
        val global = TileSplitter.mapTileBoxToGlobal(localBox, tile)

        assertNotNull(global)
        assertEquals(0.4f, global!!.left, 1e-5f)
        assertEquals(0.4f, global.top, 1e-5f)
        assertEquals(0.7f, global.right, 1e-5f)
        assertEquals(0.7f, global.bottom, 1e-5f)
    }
}
