package com.eyeassist.gaze

import android.app.Activity
import android.content.Context
import androidx.lifecycle.LifecycleOwner
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.embedding.engine.plugins.activity.ActivityAware
import io.flutter.embedding.engine.plugins.activity.ActivityPluginBinding
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel

/**
 * Flutter plugin entrypoint exposing:
 *   - MethodChannel: com.eyeassist.gaze/methods
 *   - EventChannel:  com.eyeassist.gaze/features
 */
class EyeAssistGazePlugin :
    FlutterPlugin,
    ActivityAware,
    MethodChannel.MethodCallHandler,
    EventChannel.StreamHandler {

    private lateinit var applicationContext: Context
    private lateinit var methodChannel: MethodChannel
    private lateinit var eventChannel: EventChannel

    private var activity: Activity? = null
    private var eventSink: EventChannel.EventSink? = null
    private var controller: FaceLandmarkerController? = null

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        applicationContext = binding.applicationContext
        methodChannel = MethodChannel(binding.binaryMessenger, "com.eyeassist.gaze/methods")
        methodChannel.setMethodCallHandler(this)

        eventChannel = EventChannel(binding.binaryMessenger, "com.eyeassist.gaze/features")
        eventChannel.setStreamHandler(this)
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        methodChannel.setMethodCallHandler(null)
        eventChannel.setStreamHandler(null)
        controller?.dispose()
        controller = null
    }

    override fun onAttachedToActivity(binding: ActivityPluginBinding) {
        activity = binding.activity
    }

    override fun onDetachedFromActivityForConfigChanges() {
        activity = null
    }

    override fun onReattachedToActivityForConfigChanges(binding: ActivityPluginBinding) {
        activity = binding.activity
    }

    override fun onDetachedFromActivity() {
        controller?.stop()
        activity = null
    }

    override fun onListen(arguments: Any?, events: EventChannel.EventSink?) {
        eventSink = events
    }

    override fun onCancel(arguments: Any?) {
        eventSink = null
    }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        when (call.method) {
            "initialize" -> {
                try {
                    val targetFps = call.argument<Int>("targetFps") ?: 30
                    val useGpu = call.argument<Boolean>("useGpuDelegate") ?: true
                    val modelAssetPath = call.argument<String>("modelAssetPath")
                        ?: "face_landmarker.task"

                    controller?.dispose()
                    controller = FaceLandmarkerController(
                        context = applicationContext,
                        onFeaturePacket = { packet -> eventSink?.success(packet) },
                        onError = { code, message -> eventSink?.error(code, message, null) },
                    ).apply {
                        initialize(modelAssetPath, targetFps, useGpu)
                    }
                    result.success(null)
                } catch (e: Exception) {
                    result.error("INIT_FAILED", e.message, null)
                }
            }

            "start" -> {
                val lifecycleOwner = activity as? LifecycleOwner
                if (lifecycleOwner == null) {
                    result.error(
                        "NO_LIFECYCLE_OWNER",
                        "Host Android Activity must implement LifecycleOwner (FlutterFragmentActivity / FlutterActivity).",
                        null,
                    )
                    return
                }
                val ctrl = controller
                if (ctrl == null) {
                    result.error("NOT_INITIALIZED", "Call initialize() before start().", null)
                    return
                }
                ctrl.start(lifecycleOwner)
                result.success(null)
            }

            "pause" -> {
                controller?.pause()
                result.success(null)
            }

            "resume" -> {
                controller?.resume()
                result.success(null)
            }

            "stop" -> {
                controller?.stop()
                result.success(null)
            }

            "dispose" -> {
                controller?.dispose()
                controller = null
                result.success(null)
            }

            else -> result.notImplemented()
        }
    }
}
