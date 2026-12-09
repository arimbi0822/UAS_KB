package zoya.arimbi.uaskb.ml

import android.content.res.AssetManager
import android.graphics.Bitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.tensorflow.lite.Interpreter
import zoya.arimbi.uaskb.data.model.DetectionResult
import zoya.arimbi.uaskb.data.model.InferenceMetrics
import java.io.FileInputStream
import java.io.FileNotFoundException
import java.nio.ByteBuffer
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

sealed interface DetectionOutcome {
    data class Success(
        val detections: List<DetectionResult>,
        val metrics: InferenceMetrics
    ) : DetectionOutcome

    data class Unavailable(
        val status: ModelAssetStatus
    ) : DetectionOutcome

    data class Error(
        val message: String,
        val cause: Throwable? = null
    ) : DetectionOutcome
}

/**
 * Offline on-device YOLOv8n TFLite detector supporting both single-frame and
 * SAHI-inspired 2x2 overlapping grid-tiling inference.
 */
class CornTfliteDetector(
    private val assetManager: AssetManager,
    private val modelAssetPath: String = DEFAULT_MODEL_ASSET_PATH,
    private val numThreads: Int = 4
) : AutoCloseable {

    private val interpreterMutex = Mutex()
    private var interpreter: Interpreter? = null
    private var inputSize: Int = DEFAULT_INPUT_SIZE
    private var outputShape: IntArray = intArrayOf(1, 6, 8400)
    private var currentStatus: ModelAssetStatus = ModelAssetStatus.ModelNotFound(modelAssetPath)

    val status: ModelAssetStatus get() = currentStatus

    suspend fun initialize(): ModelAssetStatus = withContext(Dispatchers.IO) {
        interpreterMutex.withLock {
            interpreter?.close()
            interpreter = null

            try {
                val mappedModel = loadMappedModel(assetManager, modelAssetPath)
                val options = Interpreter.Options().apply {
                    setNumThreads(numThreads)
                }
                val tflite = Interpreter(mappedModel, options)
                val inShape = tflite.getInputTensor(0).shape()
                val outShape = tflite.getOutputTensor(0).shape()

                val resolvedInputSize = if (inShape.size >= 3 && inShape[1] > 0) {
                    inShape[1]
                } else {
                    DEFAULT_INPUT_SIZE
                }

                inputSize = resolvedInputSize
                outputShape = outShape
                interpreter = tflite

                val isTransposed = outShape.size == 3 && outShape[1] < outShape[2]
                currentStatus = ModelAssetStatus.Ready(
                    assetPath = modelAssetPath,
                    inputWidth = resolvedInputSize,
                    inputHeight = resolvedInputSize,
                    isTransposedOutput = isTransposed
                )
            } catch (_: FileNotFoundException) {
                currentStatus = ModelAssetStatus.ModelNotFound(modelAssetPath)
            } catch (t: Throwable) {
                currentStatus = ModelAssetStatus.ModelLoadError(
                    message = t.message ?: "Failed to load TFLite model",
                    cause = t
                )
            }
            currentStatus
        }
    }

    suspend fun detect(
        bitmap: Bitmap,
        useTiling: Boolean,
        confThreshold: Float = 0.35f,
        iouThreshold: Float = 0.45f
    ): DetectionOutcome = withContext(Dispatchers.Default) {
        interpreterMutex.withLock {
            val activeInterpreter = interpreter
            if (activeInterpreter == null) {
                return@withLock DetectionOutcome.Unavailable(currentStatus)
            }

            try {
                val totalStart = System.currentTimeMillis()
                var preprocessTotalMs = 0L
                var inferenceTotalMs = 0L
                var postprocessTotalMs = 0L

                val rawDetections = mutableListOf<DetectionResult>()
                val tileSpecs = if (useTiling) {
                    TileSplitter.computeTileSpecs(
                        imageWidth = bitmap.width,
                        imageHeight = bitmap.height,
                        gridRows = 2,
                        gridCols = 2,
                        overlapRatio = 0.2f,
                        includeFullFrame = true
                    )
                } else {
                    listOf(
                        TileSpec(
                            leftPx = 0,
                            topPx = 0,
                            widthPx = bitmap.width,
                            heightPx = bitmap.height,
                            normOffsetX = 0f,
                            normOffsetY = 0f,
                            normWidthRatio = 1f,
                            normHeightRatio = 1f
                        )
                    )
                }

                val outputElementCount = outputShape.fold(1) { acc, dim -> acc * dim }
                val outputFloatArray = FloatArray(outputElementCount)
                val outputBuffer = ByteBuffer.allocateDirect(4 * outputElementCount).apply {
                    order(java.nio.ByteOrder.nativeOrder())
                }

                for (tile in tileSpecs) {
                    val isFullFrame = tile.leftPx == 0 &&
                        tile.topPx == 0 &&
                        tile.widthPx == bitmap.width &&
                        tile.heightPx == bitmap.height

                    val tileBitmap = if (isFullFrame) {
                        bitmap
                    } else {
                        Bitmap.createBitmap(
                            bitmap,
                            tile.leftPx,
                            tile.topPx,
                            tile.widthPx,
                            tile.heightPx
                        )
                    }

                    val t0 = System.currentTimeMillis()
                    val (inputBuffer, letterboxMeta) = LetterboxPreprocessor.preprocess(
                        bitmap = tileBitmap,
                        targetSize = inputSize
                    )
                    if (!isFullFrame) {
                        tileBitmap.recycle()
                    }
                    val t1 = System.currentTimeMillis()
                    preprocessTotalMs += (t1 - t0)

                    outputBuffer.clear()
                    activeInterpreter.run(inputBuffer, outputBuffer)
                    outputBuffer.rewind()
                    outputBuffer.asFloatBuffer().get(outputFloatArray)
                    val t2 = System.currentTimeMillis()
                    inferenceTotalMs += (t2 - t1)

                    val tileDetections = YoloV8PostProcessor.parseOutput(
                        outputBuffer = outputFloatArray,
                        shape = outputShape,
                        confThreshold = confThreshold,
                        letterboxMeta = letterboxMeta
                    )

                    for (det in tileDetections) {
                        val globalBox = if (isFullFrame) {
                            det.box
                        } else {
                            TileSplitter.mapTileBoxToGlobal(det.box, tile)
                        }
                        if (globalBox != null) {
                            rawDetections.add(det.copy(box = globalBox))
                        }
                    }
                    val t3 = System.currentTimeMillis()
                    postprocessTotalMs += (t3 - t2)
                }

                val nmsStart = System.currentTimeMillis()
                val mergedDetections = YoloV8PostProcessor.applyNms(
                    detections = rawDetections,
                    iouThreshold = iouThreshold,
                    classAgnostic = true
                )
                val nmsEnd = System.currentTimeMillis()
                postprocessTotalMs += (nmsEnd - nmsStart)

                val totalMs = nmsEnd - totalStart
                val metrics = InferenceMetrics(
                    preprocessMs = preprocessTotalMs,
                    inferenceMs = inferenceTotalMs,
                    postprocessMs = postprocessTotalMs,
                    totalMs = totalMs,
                    tileCount = tileSpecs.size,
                    usedTiling = useTiling
                )

                DetectionOutcome.Success(
                    detections = mergedDetections,
                    metrics = metrics
                )
            } catch (t: Throwable) {
                DetectionOutcome.Error(
                    message = t.message ?: "Inference failed",
                    cause = t
                )
            }
        }
    }

    override fun close() {
        interpreter?.close()
        interpreter = null
    }

    private fun loadMappedModel(assetManager: AssetManager, assetPath: String): MappedByteBuffer {
        assetManager.openFd(assetPath).use { afd ->
            FileInputStream(afd.fileDescriptor).use { fis ->
                val channel = fis.channel
                return channel.map(
                    FileChannel.MapMode.READ_ONLY,
                    afd.startOffset,
                    afd.declaredLength
                )
            }
        }
    }

    companion object {
        const val DEFAULT_MODEL_ASSET_PATH = "yolov8n_corn.tflite"
        const val DEFAULT_INPUT_SIZE = 640
    }
}
