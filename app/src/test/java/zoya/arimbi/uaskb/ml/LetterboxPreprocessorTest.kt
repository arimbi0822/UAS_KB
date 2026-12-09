package zoya.arimbi.uaskb.ml

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

class LetterboxPreprocessorTest {

    @Test
    fun `computeLetterboxMeta preserves aspect ratio for landscape image`() {
        val meta = LetterboxPreprocessor.computeLetterboxMeta(
            srcWidth = 1280,
            srcHeight = 640,
            targetSize = 640
        )

        assertEquals(0.5f, meta.scale, 1e-5f)
        assertEquals(0.0f, meta.padX, 1e-5f)
        assertEquals(160.0f, meta.padY, 1e-5f)
    }

    @Test
    fun `computeLetterboxMeta preserves aspect ratio for portrait image`() {
        val meta = LetterboxPreprocessor.computeLetterboxMeta(
            srcWidth = 640,
            srcHeight = 1280,
            targetSize = 640
        )

        assertEquals(0.5f, meta.scale, 1e-5f)
        assertEquals(160.0f, meta.padX, 1e-5f)
        assertEquals(0.0f, meta.padY, 1e-5f)
    }

    @Test
    fun `mapBoxToNormalizedOriginal removes padding and maps center box accurately`() {
        val meta = LetterboxPreprocessor.computeLetterboxMeta(1280, 640, 640)
        // Image occupies y in [160, 480] out of 640 => normalized y in [0.25, 0.75]
        // A box spanning full width [0.0, 1.0] and middle half of image [0.375, 0.625]
        val box = LetterboxPreprocessor.mapBoxToNormalizedOriginal(
            cx = 0.5f,
            cy = 0.5f,
            w = 1.0f,
            h = 0.25f,
            meta = meta
        )

        assertNotNull(box)
        assertEquals(0.0f, box!!.left, 1e-4f)
        assertEquals(0.25f, box.top, 1e-4f)
        assertEquals(1.0f, box.right, 1e-4f)
        assertEquals(0.75f, box.bottom, 1e-4f)
    }

    @Test
    fun `mapBoxToNormalizedOriginal returns null for NaN or zero-area box`() {
        val meta = LetterboxPreprocessor.computeLetterboxMeta(640, 640, 640)

        assertNull(LetterboxPreprocessor.mapBoxToNormalizedOriginal(Float.NaN, 0.5f, 0.2f, 0.2f, meta))
        assertNull(LetterboxPreprocessor.mapBoxToNormalizedOriginal(0.5f, 0.5f, 0.0f, 0.2f, meta))
        assertNull(LetterboxPreprocessor.mapBoxToNormalizedOriginal(0.5f, 0.5f, 0.2f, -0.1f, meta))
    }
}
