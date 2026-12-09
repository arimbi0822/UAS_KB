package zoya.arimbi.uaskb.ui

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.view.View
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import androidx.recyclerview.widget.LinearLayoutManager
import com.google.android.material.snackbar.Snackbar
import kotlinx.coroutines.launch
import zoya.arimbi.uaskb.R
import zoya.arimbi.uaskb.databinding.ActivityMainBinding
import zoya.arimbi.uaskb.ml.ModelAssetStatus
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Main screen for CornGuard: CameraX live capture, Gallery import, bounding-box overlay,
 * live confidence slider, 2x2 tiling toggle, and multi-pour batch feasibility accumulator.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private val viewModel: MainViewModel by viewModels()
    private val pourAdapter = PourHistoryAdapter()

    private var imageCapture: ImageCapture? = null
    private var hasCameraPermission: Boolean = false

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasCameraPermission = granted
        updateCameraPermissionUi()
        if (granted) {
            startCameraX()
        }
    }

    private val galleryPickerLauncher = registerForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) {
            viewModel.analyzeUri(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        ViewCompat.setOnApplyWindowInsetsListener(binding.main) { v, insets ->
            val systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom)
            insets
        }

        setupUiListeners()
        observeUiState()
        checkAndRequestCameraPermission()
    }

    private fun setupUiListeners() {
        binding.rvPourHistory.apply {
            layoutManager = LinearLayoutManager(this@MainActivity)
            adapter = pourAdapter
        }

        binding.btnCapture.setOnClickListener {
            captureFromCameraX()
        }

        binding.btnGallery.setOnClickListener {
            galleryPickerLauncher.launch(
                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
            )
        }

        binding.btnLiveCamera.setOnClickListener {
            viewModel.clearPreview()
        }

        binding.btnGrantCamera.setOnClickListener {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }

        binding.switchTiling.setOnCheckedChangeListener { _, isChecked ->
            if (viewModel.uiState.value.tilingEnabled != isChecked) {
                viewModel.setTilingEnabled(isChecked)
            }
        }

        binding.sliderConfidence.addOnChangeListener { _, value, fromUser ->
            if (fromUser) {
                viewModel.setConfidenceThreshold(value)
            }
        }

        binding.btnAddToBatch.setOnClickListener {
            viewModel.addCurrentPourToBatch()
        }

        binding.btnResetBatch.setOnClickListener {
            viewModel.resetBatch()
        }
    }

    private fun observeUiState() {
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                viewModel.uiState.collect { state ->
                    renderState(state)
                }
            }
        }
    }

    private fun renderState(state: MainUiState) {
        // 1. Model status banner & readiness chip
        when (val status = state.modelStatus) {
            is ModelAssetStatus.Ready -> {
                binding.cardModelBanner.visibility = View.GONE
                binding.tvModelReadyChip.visibility = View.VISIBLE
            }
            is ModelAssetStatus.ModelNotFound -> {
                binding.tvModelReadyChip.visibility = View.GONE
                binding.cardModelBanner.visibility = View.VISIBLE
                binding.tvModelBannerTitle.text = getString(R.string.model_missing_title)
                binding.tvModelBannerBody.text =
                    getString(R.string.model_missing_body, status.expectedAssetPath)
            }
            is ModelAssetStatus.ModelLoadError -> {
                binding.tvModelReadyChip.visibility = View.GONE
                binding.cardModelBanner.visibility = View.VISIBLE
                binding.tvModelBannerTitle.text = getString(R.string.model_error_title)
                binding.tvModelBannerBody.text = status.message
            }
        }

        // 2. Preview / Result Image + Overlay
        val bitmap = state.previewBitmap
        if (bitmap != null) {
            binding.ivCapturedPreview.visibility = View.VISIBLE
            binding.ivCapturedPreview.setImageBitmap(bitmap)
            binding.previewView.visibility = View.INVISIBLE
            binding.detectionOverlay.setDetections(
                detections = state.latestDetections,
                sourceWidth = bitmap.width,
                sourceHeight = bitmap.height
            )
            binding.btnLiveCamera.visibility = if (hasCameraPermission) View.VISIBLE else View.GONE
        } else {
            binding.ivCapturedPreview.visibility = View.GONE
            binding.ivCapturedPreview.setImageDrawable(null)
            binding.previewView.visibility = View.VISIBLE
            binding.detectionOverlay.setDetections(emptyList(), 0, 0)
            binding.btnLiveCamera.visibility = View.GONE
        }

        // 3. Processing & Action Enablement
        binding.progressOverlay.visibility = if (state.isProcessing) View.VISIBLE else View.GONE
        binding.btnCapture.isEnabled = state.isModelReady && !state.isProcessing && hasCameraPermission
        binding.btnGallery.isEnabled = state.isModelReady && !state.isProcessing
        binding.switchTiling.isEnabled = state.isModelReady && !state.isProcessing
        if (binding.switchTiling.isChecked != state.tilingEnabled) {
            binding.switchTiling.isChecked = state.tilingEnabled
        }

        // 4. Confidence Slider
        val confPct = (state.confidenceThreshold * 100f).roundToInt()
        binding.tvConfidenceLabel.text = getString(R.string.confidence_label, confPct)
        if (kotlin.math.abs(binding.sliderConfidence.value - state.confidenceThreshold) > 0.001f) {
            binding.sliderConfidence.value = state.confidenceThreshold
        }

        // 5. Current Pour Summary Card
        val pour = state.latestPour
        if (pour != null) {
            binding.tvGoodCount.text = pour.goodCount.toString()
            binding.tvDefectCount.text = pour.defectCount.toString()
            binding.tvTotalCount.text = pour.totalCount.toString()
            binding.tvGoodPercent.text = String.format(Locale.US, "%.1f%%", pour.goodPercentage)

            val feasibleColor = ContextCompat.getColor(
                this,
                if (pour.isFeasible) R.color.corn_good else R.color.corn_defect
            )
            val feasibleBg = ContextCompat.getColor(
                this,
                if (pour.isFeasible) R.color.corn_good_bg else R.color.corn_defect_bg
            )
            binding.tvPourFeasibilityBadge.text = getString(
                if (pour.isFeasible) R.string.status_feasible else R.string.status_not_feasible
            )
            binding.tvPourFeasibilityBadge.setTextColor(feasibleColor)
            binding.tvPourFeasibilityBadge.setBackgroundColor(feasibleBg)

            binding.tvInferenceMetrics.visibility = View.VISIBLE
            binding.tvInferenceMetrics.text = if (pour.metrics.usedTiling) {
                getString(
                    R.string.metrics_format_tiled,
                    pour.metrics.totalMs,
                    pour.metrics.tileCount
                )
            } else {
                getString(
                    R.string.metrics_format,
                    pour.metrics.totalMs,
                    pour.metrics.tileCount
                )
            }
        } else {
            binding.tvGoodCount.text = "0"
            binding.tvDefectCount.text = "0"
            binding.tvTotalCount.text = "0"
            binding.tvGoodPercent.text = "0.0%"
            binding.tvPourFeasibilityBadge.text = getString(R.string.status_no_result)
            binding.tvPourFeasibilityBadge.setTextColor(
                ContextCompat.getColor(this, R.color.corn_text_secondary)
            )
            binding.tvPourFeasibilityBadge.setBackgroundColor(
                ContextCompat.getColor(this, R.color.corn_surface)
            )
            binding.tvInferenceMetrics.visibility = View.GONE
        }
        binding.btnAddToBatch.isEnabled = state.canAddToBatch

        // 6. Multi-Pour Batch Summary Card
        val batch = state.batchSummary
        binding.tvBatchPoursCount.text = getString(R.string.batch_pours_count, batch.pours.size)
        binding.tvBatchTotals.text = getString(
            R.string.batch_totals_format,
            batch.totalGood,
            batch.totalDefect,
            batch.goodPercentage
        )

        val hasPours = batch.pours.isNotEmpty()
        binding.tvBatchEmptyHint.visibility = if (hasPours) View.GONE else View.VISIBLE
        binding.rvPourHistory.visibility = if (hasPours) View.VISIBLE else View.GONE
        binding.btnResetBatch.isEnabled = hasPours
        pourAdapter.submitList(batch.pours)

        if (hasPours) {
            val batchColor = ContextCompat.getColor(
                this,
                if (batch.isFeasible) R.color.corn_good else R.color.corn_defect
            )
            val batchBg = ContextCompat.getColor(
                this,
                if (batch.isFeasible) R.color.corn_good_bg else R.color.corn_defect_bg
            )
            binding.tvBatchFeasibilityBadge.text = getString(
                if (batch.isFeasible) R.string.status_feasible else R.string.status_not_feasible
            )
            binding.tvBatchFeasibilityBadge.setTextColor(batchColor)
            binding.tvBatchFeasibilityBadge.setBackgroundColor(batchBg)
        } else {
            binding.tvBatchFeasibilityBadge.text = getString(R.string.status_not_feasible)
            binding.tvBatchFeasibilityBadge.setTextColor(
                ContextCompat.getColor(this, R.color.corn_text_secondary)
            )
            binding.tvBatchFeasibilityBadge.setBackgroundColor(
                ContextCompat.getColor(this, R.color.corn_surface)
            )
        }

        // 7. Transient Status Message
        state.statusMessage?.let { msg ->
            Snackbar.make(binding.root, msg, Snackbar.LENGTH_SHORT).show()
            viewModel.clearStatusMessage()
        }
    }

    private fun checkAndRequestCameraPermission() {
        hasCameraPermission = ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED

        updateCameraPermissionUi()
        if (hasCameraPermission) {
            startCameraX()
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun updateCameraPermissionUi() {
        binding.cameraPermissionPlaceholder.visibility =
            if (hasCameraPermission) View.GONE else View.VISIBLE
        binding.tvCameraPermissionMsg.text = getString(R.string.camera_permission_denied_msg)
        binding.btnGrantCamera.visibility = View.VISIBLE
    }

    private fun startCameraX() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            try {
                val cameraProvider = cameraProviderFuture.get()
                val preview = Preview.Builder().build().also {
                    it.surfaceProvider = binding.previewView.surfaceProvider
                }
                val capture = ImageCapture.Builder()
                    .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                    .build()

                imageCapture = capture
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    capture
                )
            } catch (_: Exception) {
                binding.cameraPermissionPlaceholder.visibility = View.VISIBLE
                binding.tvCameraPermissionMsg.text = getString(R.string.camera_init_failed)
                binding.btnGrantCamera.visibility = View.GONE
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun captureFromCameraX() {
        val capture = imageCapture ?: return
        capture.takePicture(
            ContextCompat.getMainExecutor(this),
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    viewModel.analyzeImageProxy(image)
                }

                override fun onError(exception: ImageCaptureException) {
                    Snackbar.make(
                        binding.root,
                        getString(R.string.capture_error, exception.message ?: "Tidak diketahui"),
                        Snackbar.LENGTH_SHORT
                    ).show()
                }
            }
        )
    }
}
