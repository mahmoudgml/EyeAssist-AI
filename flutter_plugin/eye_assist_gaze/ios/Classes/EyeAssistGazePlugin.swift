import Flutter
import UIKit

/// Flutter plugin entrypoint exposing:
///   - MethodChannel: com.eyeassist.gaze/methods
///   - EventChannel:  com.eyeassist.gaze/features
public class EyeAssistGazePlugin: NSObject, FlutterPlugin, FlutterStreamHandler {

  private var eventSink: FlutterEventSink?
  private var controller: FaceLandmarkerController?

  public static func register(with registrar: FlutterPluginRegistrar) {
    let instance = EyeAssistGazePlugin()

    let methodChannel = FlutterMethodChannel(
      name: "com.eyeassist.gaze/methods",
      binaryMessenger: registrar.messenger()
    )
    registrar.addMethodCallDelegate(instance, channel: methodChannel)

    let eventChannel = FlutterEventChannel(
      name: "com.eyeassist.gaze/features",
      binaryMessenger: registrar.messenger()
    )
    eventChannel.setStreamHandler(instance)
  }

  public func onListen(
    withArguments arguments: Any?,
    eventSink events: @escaping FlutterEventSink
  ) -> FlutterError? {
    self.eventSink = events
    return nil
  }

  public func onCancel(withArguments arguments: Any?) -> FlutterError? {
    self.eventSink = nil
    return nil
  }

  public func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    switch call.method {
    case "initialize":
      let args = call.arguments as? [String: Any] ?? [:]
      let targetFps = args["targetFps"] as? Int ?? 30
      let modelAssetPath = args["modelAssetPath"] as? String ?? "face_landmarker.task"

      controller?.dispose()
      let ctrl = FaceLandmarkerController(
        onFeaturePacket: { [weak self] packet in
          self?.eventSink?(packet)
        },
        onError: { [weak self] code, message in
          self?.eventSink?(FlutterError(code: code, message: message, details: nil))
        }
      )
      do {
        try ctrl.initialize(modelAssetPath: modelAssetPath, targetFps: targetFps)
        controller = ctrl
        result(nil)
      } catch {
        result(FlutterError(code: "INIT_FAILED", message: error.localizedDescription, details: nil))
      }

    case "start":
      guard let ctrl = controller else {
        result(FlutterError(code: "NOT_INITIALIZED", message: "Call initialize() before start().", details: nil))
        return
      }
      ctrl.start()
      result(nil)

    case "pause":
      controller?.pause()
      result(nil)

    case "resume":
      controller?.resume()
      result(nil)

    case "stop":
      controller?.stop()
      result(nil)

    case "dispose":
      controller?.dispose()
      controller = nil
      result(nil)

    default:
      result(FlutterMethodNotImplemented)
    }
  }
}
