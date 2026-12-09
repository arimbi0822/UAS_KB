package zoya.arimbi.uaskb.ui

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import androidx.camera.core.ImageProxy
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import zoya.arimbi.uaskb.data.model.BatchSummary
import zoya.arimbi.uaskb.data.model.DetectionResult
import zoya.arimbi.uaskb.ml.BatchQualityEvaluator
import zoya.arimbi.uaskb.ml.CornTfliteDetector
import zoya.arimbi.uaskb.ml.DetectionOutcome
import zoya.arimbi.uaskb.ml.ModelAssetStatus
import zoya.arimbi.uaskb.util.BitmapUtils

/**
 * Coordinates offline TFLite model lifecycle, image analysis, live confidence filtering,
 * 2x2 tiling toggles, and multi-pour batch session accumulation.
 */
class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val detector = CornTfliteDetector(application.assets)

    private val _uiState = MutableStateFlow(MainUiState())
    val uiState: StateFlow<MainUiState> = _uiState.asStateFlow()

    private var rawCachedDetections: List<DetectionResult> = emptyList()
    private var cachedFloorConfidence: Float = MIN_CACHE_CONFIDENCE

    init {
        viewModelScope.launch {
            val status = detector.initialize()
            _uiState.update { it.copy(modelStatus = status) }
        }
    }

    fun analyzeUri(uri: Uri) {
        val current = _uiState.value
        if (!current.isModelReady || current.isProcessing) return

        viewModelScope.launch {
            _uiState.update { it.copy(isProcessing = true, statusMessage = null) }
            val bitmap = withContext(Dispatchers.IO) {
                BitmapUtils.decodeSampledBitmapFromUri(
                    contentResolver = getApplication<Application>().contentResolver,
                    uri = uri
                )
            }
            if (bitmap == null) {
                _uiState.update {
                    it.copy(
                        isProcessing = false,
                        statusMessage = "Gagal membaca gambar yang dipilih."
                    )
                }
                return@launch
            }
            runDetectionOnBitmap(bitmap)
        }
    }

    fun analyzeImageProxy(imageProxy: ImageProxy) {
        val current = _uiState.value
        if (!current.isModelReady || current.isProcessing) {
            imageProxy.close()
            return
        }

        viewModelScope.launch {
            _uiState.update { it.copy(isProcessing = true, statusMessage = null) }
            val bitmap = withContext(Dispatchers.Default) {
                try {
                    BitmapUtils.imageProxyToBitmap(imageProxy)
                } finally {
                    imageProxy.close()
                }
            }
            runDetectionOnBitmap(bitmap)
        }
    }

    fun setTilingEnabled(enabled: Boolean) {
        val prev = _uiState.value
        if (prev.tilingEnabled == enabled) return
        _uiState.update { it.copy(tilingEnabled = enabled) }

        val bitmap = prev.previewBitmap
        if (bitmap != null && prev.isModelReady && !prev.isProcessing) {
            viewModelScope.launch {
                _uiState.update { it.copy(isProcessing = true, statusMessage = null) }
                runDetectionOnBitmap(bitmap)
            }
        }
    }

    fun setConfidenceThreshold(threshold: Float) {
        val clamped = threshold.coerceIn(MIN_SLIDER_CONFIDENCE, MAX_SLIDER_CONFIDENCE)
        val current = _uiState.value

        if (current.latestMetrics != null && clamped >= cachedFloorConfidence) {
            val filtered = rawCachedDetections.filter { it.confidence >= clamped }
            val nextPourId = current.batchSummary.pours.size + 1
            val updatedPour = BatchQualityEvaluator.evaluatePour(
                pourId = nextPourId,
                detections = filtered,
                metrics = current.latestMetrics
            )
            _uiState.update {
                it.copy(
                    confidenceThreshold = clamped,
                    latestDetections = filtered,
                    latestPour = updatedPour
                )
            }
        } else {
            _uiState.update { it.copy(confidenceThreshold = clamped) }
            val bitmap = current.previewBitmap
            if (bitmap != null && current.isModelReady && !current.isProcessing) {
                viewModelScope.launch {
                    _uiState.update { it.copy(isProcessing = true, statusMessage = null) }
                    runDetectionOnBitmap(bitmap)
                }
            }
        }
    }

    fun addCurrentPourToBatch() {
        val current = _uiState.value
        val pour = current.latestPour ?: return
        if (current.isProcessing) return

        val nextPourId = current.batchSummary.pours.size + 1
        val committedPour = pour.copy(pourId = nextPourId)
        val updatedPours = current.batchSummary.pours + committedPour
        val updatedSummary = BatchQualityEvaluator.summarizeBatch(
            sessionId = current.batchSummary.sessionId,
            pours = updatedPours
        )

        _uiState.update {
            it.copy(
                batchSummary = updatedSummary,
                statusMessage = "Tuangan #$nextPourId ditambahkan ke batch"
            )
        }
    }

    fun resetBatch() {
        val freshSessionId = "batch-${System.currentTimeMillis()}"
        _uiState.update {
            it.copy(
                batchSummary = BatchSummary.empty(sessionId = freshSessionId),
                statusMessage = null
            )
        }
    }

    fun clearPreview() {
        rawCachedDetections = emptyList()
        _uiState.update {
            it.copy(
                previewBitmap = null,
                latestDetections = emptyList(),
                latestMetrics = null,
                latestPour = null,
                statusMessage = null
            )
        }
    }

    fun clearStatusMessage() {
        _uiState.update { it.copy(statusMessage = null) }
    }

    private suspend fun runDetectionOnBitmap(bitmap: Bitmap) {
        val state = _uiState.value
        val fetchThreshold = minOf(state.confidenceThreshold, MIN_CACHE_CONFIDENCE)

        _uiState.update { it.copy(previewBitmap = bitmap) }

        when (
            val outcome = detector.detect(
                bitmap = bitmap,
                useTiling = state.tilingEnabled,
                confThreshold = fetchThreshold,
                iouThreshold = state.iouThreshold
            )
        ) {
            is DetectionOutcome.Success -> {
                rawCachedDetections = outcome.detections
                cachedFloorConfidence = fetchThreshold

                val activeThreshold = _uiState.value.confidenceThreshold
                val filtered = outcome.detections.filter { it.confidence >= activeThreshold }
                val nextPourId = _uiState.value.batchSummary.pours.size + 1
                val pour = BatchQualityEvaluator.evaluatePour(
                    pourId = nextPourId,
                    detections = filtered,
                    metrics = outcome.metrics
                )

                _uiState.update {
                    it.copy(
                        isProcessing = false,
                        latestDetections = filtered,
                        latestMetrics = outcome.metrics,
                        latestPour = pour,
                        statusMessage = null
                    )
                }
            }

            is DetectionOutcome.Unavailable -> {
                rawCachedDetections = emptyList()
                val msg = when (val s = outcome.status) {
                    is ModelAssetStatus.ModelNotFound ->
                        "Model tidak ditemukan: ${s.expectedAssetPath}"
                    is ModelAssetStatus.ModelLoadError -> s.message
                    is ModelAssetStatus.Ready -> null
                }
                _uiState.update {
                    it.copy(
                        isProcessing = false,
                        modelStatus = outcome.status,
                        statusMessage = msg
                    )
                }
            }

            is DetectionOutcome.Error -> {
                _uiState.update {
                    it.copy(
                        isProcessing = false,
                        statusMessage = outcome.message
                    )
                }
            }
        }
    }

    override fun onCleared() {
        super.onCleared()
        detector.close()
    }

    companion object {
        private const val MIN_CACHE_CONFIDENCE = 0.15f
        private const val MIN_SLIDER_CONFIDENCE = 0.15f
        private const val MAX_SLIDER_CONFIDENCE = 0.90f
    }
}
