package com.eyeassist.gaze

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Size
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Manages CameraX front-camera streaming and MediaPipe FaceLandmarker LIVE_STREAM inference.
 */
class FaceLandmarkerController(
    private val context: Context,
    private val onFeaturePacket: (Map<String, Any>) -> Unit,
    private val onError: (String, String) -> Unit,
) {
    private val mainHandler = Handler(Looper.getMainLooper())
    private val cameraExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val isPaused = AtomicBoolean(false)

    private var faceLandmarker: FaceLandmarker? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var minFrameIntervalMs: Long = 33L
    private var lastSubmittedMs: Long = 0L

    fun initialize(
        modelAssetPath: String,
        targetFps: Int,
        useGpuDelegate: Boolean,
    ) {
        minFrameIntervalMs = (1000L / targetFps.coerceIn(5, 60))
        faceLandmarker?.close()
        faceLandmarker = createLandmarker(modelAssetPath, useGpuDelegate)
            ?: createLandmarker(modelAssetPath, false)
            ?: throw IllegalStateException(
                "Failed to initialize MediaPipe FaceLandmarker with model '$modelAssetPath'. " +
                    "Ensure face_landmarker.task is bundled in android/app/src/main/assets/."
            )
    }

    private fun createLandmarker(modelAssetPath: String, useGpu: Boolean): FaceLandmarker? {
        return try {
            val baseOptions = BaseOptions.builder()
                .setModelAssetPath(modelAssetPath)
                .setDelegate(if (useGpu) Delegate.GPU else Delegate.CPU)
                .build()

            val options = FaceLandmarker.FaceLandmarkerOptions.builder()
                .setBaseOptions(baseOptions)
                .setRunningMode(RunningMode.LIVE_STREAM)
                .setNumFaces(1)
                .setOutputFaceBlendshapes(true)
                .setOutputFacialTransformationMatrixes(true)
                .setMinFaceDetectionConfidence(0.5f)
                .setMinFacePresenceConfidence(0.5f)
                .setMinTrackingConfidence(0.5f)
                .setResultListener { result, _ ->
                    val packet = FeaturePacketMapper.toPacket(result, System.currentTimeMillis())
                    mainHandler.post { onFeaturePacket(packet) }
                }
                .setErrorListener { error ->
                    mainHandler.post {
                        onError("MEDIAPIPE_ERROR", error.message ?: "Unknown MediaPipe runtime error")
                    }
                }
                .build()

            FaceLandmarker.createFromOptions(context, options)
        } catch (_: Throwable) {
            null
        }
    }

    fun start(lifecycleOwner: LifecycleOwner) {
        isPaused.set(false)
        val providerFuture = ProcessCameraProvider.getInstance(context)
        providerFuture.addListener({
            try {
                val provider = providerFuture.get()
                cameraProvider = provider

                val analysis = ImageAnalysis.Builder()
                    .setTargetResolution(Size(640, 480))
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()

                analysis.setAnalyzer(cameraExecutor) { imageProxy ->
                    processImageProxy(imageProxy)
                }

                provider.unbindAll()
                provider.bindToLifecycle(
                    lifecycleOwner,
                    CameraSelector.DEFAULT_FRONT_CAMERA,
                    analysis,
                )
            } catch (e: Exception) {
                onError("CAMERA_START_FAILED", e.message ?: "Failed to bind front camera")
            }
        }, ContextCompat.getMainExecutor(context))
    }

    private fun processImageProxy(imageProxy: ImageProxy) {
        try {
            if (isPaused.get()) return
            val landmarker = faceLandmarker ?: return

            val now = SystemClock.uptimeMillis()
            if (now - lastSubmittedMs < minFrameIntervalMs) return
            lastSubmittedMs = now

            val bitmapBuffer = Bitmap.createBitmap(
                imageProxy.width,
                imageProxy.height,
                Bitmap.Config.ARGB_8888,
            )
            imageProxy.planes[0].buffer.rewind()
            bitmapBuffer.copyPixelsFromBuffer(imageProxy.planes[0].buffer)

            // Rotate to upright screen coordinates, then mirror horizontally for front camera.
            // Omit an unrotated pivot because postRotate(90/270) swaps width and height;
            // Bitmap.createBitmap automatically normalizes the transformed bounding box.
            val matrix = Matrix().apply {
                postRotate(imageProxy.imageInfo.rotationDegrees.toFloat())
                postScale(-1f, 1f)
            }
            val uprightBitmap = Bitmap.createBitmap(
                bitmapBuffer,
                0,
                0,
                bitmapBuffer.width,
                bitmapBuffer.height,
                matrix,
                true,
            )
            if (uprightBitmap != bitmapBuffer) {
                bitmapBuffer.recycle()
            }

            val mpImage = BitmapImageBuilder(uprightBitmap).build()
            landmarker.detectAsync(mpImage, now)
        } catch (e: Exception) {
            mainHandler.post {
                onError("FRAME_PROCESSING_ERROR", e.message ?: "Error processing camera frame")
            }
        } finally {
            imageProxy.close()
        }
    }

    fun pause() {
        isPaused.set(true)
    }

    fun resume() {
        isPaused.set(false)
    }

    fun stop() {
        isPaused.set(true)
        mainHandler.post {
            cameraProvider?.unbindAll()
        }
    }

    fun dispose() {
        stop()
        if (!cameraExecutor.isShutdown) {
            cameraExecutor.execute {
                faceLandmarker?.close()
                faceLandmarker = null
            }
            cameraExecutor.shutdown()
        } else {
            faceLandmarker?.close()
            faceLandmarker = null
        }
    }
}
