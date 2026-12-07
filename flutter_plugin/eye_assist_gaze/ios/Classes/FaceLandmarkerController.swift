import AVFoundation
import Foundation
import MediaPipeTasksVision
import UIKit

/// Manages AVFoundation front-camera streaming and MediaPipe FaceLandmarker LIVE_STREAM inference.
final class FaceLandmarkerController: NSObject {

  private let sessionQueue = DispatchQueue(label: "com.eyeassist.gaze.cameraQueue")
  private let onFeaturePacket: ([String: Any]) -> Void
  private let onError: (String, String) -> Void

  private var captureSession: AVCaptureSession?
  private var faceLandmarker: FaceLandmarker?
  private var isPaused = false
  private var minFrameIntervalMs: Int64 = 33
  private var lastSubmittedMs: Int64 = 0

  init(
    onFeaturePacket: @escaping ([String: Any]) -> Void,
    onError: @escaping (String, String) -> Void
  ) {
    self.onFeaturePacket = onFeaturePacket
    self.onError = onError
    super.init()
  }

  func initialize(modelAssetPath: String, targetFps: Int) throws {
    minFrameIntervalMs = Int64(1000 / max(5, min(60, targetFps)))

    let modelName = (modelAssetPath as NSString).deletingPathExtension
    let modelExt = (modelAssetPath as NSString).pathExtension.isEmpty
      ? "task"
      : (modelAssetPath as NSString).pathExtension

    guard let path = Bundle.main.path(forResource: modelName, ofType: modelExt) else {
      throw NSError(
        domain: "com.eyeassist.gaze",
        code: 404,
        userInfo: [
          NSLocalizedDescriptionKey:
            "Could not find '\(modelAssetPath)' in the iOS Runner bundle. "
            + "Add face_landmarker.task to Runner resources in Xcode."
        ]
      )
    }

    let options = FaceLandmarkerOptions()
    options.baseOptions.modelAssetPath = path
    options.runningMode = .liveStream
    options.numFaces = 1
    options.outputFaceBlendshapes = true
    options.outputFacialTransformationMatrixes = true
    options.minFaceDetectionConfidence = 0.5
    options.minFacePresenceConfidence = 0.5
    options.minTrackingConfidence = 0.5
    options.faceLandmarkerLiveStreamDelegate = self

    faceLandmarker = try FaceLandmarker(options: options)
  }

  func start() {
    sessionQueue.async { [weak self] in
      guard let self = self else { return }
      self.isPaused = false
      if let session = self.captureSession {
        if !session.isRunning {
          session.startRunning()
        }
        return
      }

      let session = AVCaptureSession()
      session.beginConfiguration()
      session.sessionPreset = .vga640x480

      guard
        let device = AVCaptureDevice.default(
          .builtInWideAngleCamera,
          for: .video,
          position: .front
        ),
        let input = try? AVCaptureDeviceInput(device: device),
        session.canAddInput(input)
      else {
        DispatchQueue.main.async {
          self.onError("CAMERA_UNAVAILABLE", "Front RGB camera could not be initialized.")
        }
        return
      }
      session.addInput(input)

      let output = AVCaptureVideoDataOutput()
      output.videoSettings = [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
      ]
      output.alwaysDiscardsLateVideoFrames = true
      output.setSampleBufferDelegate(self, queue: self.sessionQueue)

      guard session.canAddOutput(output) else {
        DispatchQueue.main.async {
          self.onError("CAMERA_OUTPUT_ERROR", "Unable to attach video frame output.")
        }
        return
      }
      session.addOutput(output)

      if let connection = output.connection(with: .video) {
        if connection.isVideoMirroringSupported {
          connection.isVideoMirrored = true
        }
        if connection.isVideoOrientationSupported {
          connection.videoOrientation = Self.currentVideoOrientation()
        }
      }

      session.commitConfiguration()
      self.captureSession = session
      session.startRunning()
    }
  }

  func pause() {
    sessionQueue.async { [weak self] in
      self?.isPaused = true
    }
  }

  func resume() {
    sessionQueue.async { [weak self] in
      self?.isPaused = false
    }
  }

  func stop() {
    sessionQueue.async { [weak self] in
      self?.isPaused = true
      self?.captureSession?.stopRunning()
    }
  }

  func dispose() {
    stop()
    sessionQueue.async { [weak self] in
      self?.captureSession = nil
      self?.faceLandmarker = nil
    }
  }
  private static func currentVideoOrientation() -> AVCaptureVideoOrientation {
    switch UIDevice.current.orientation {
    case .landscapeLeft:
      return .landscapeRight
    case .landscapeRight:
      return .landscapeLeft
    case .portraitUpsideDown:
      return .portraitUpsideDown
    default:
      return .portrait
    }
  }
}

extension FaceLandmarkerController: AVCaptureVideoDataOutputSampleBufferDelegate {
  func captureOutput(
    _ output: AVCaptureOutput,
    didOutput sampleBuffer: CMSampleBuffer,
    from connection: AVCaptureConnection
  ) {
    guard !isPaused, let landmarker = faceLandmarker else { return }

    // Strictly monotonic uptime timestamp required by MediaPipe liveStream mode
    let uptimeMs = Int64(ProcessInfo.processInfo.systemUptime * 1000.0)
    if uptimeMs - lastSubmittedMs < minFrameIntervalMs { return }
    let monotonicMs = max(uptimeMs, lastSubmittedMs + 1)
    lastSubmittedMs = monotonicMs

    do {
      let mpImage = try MPImage(sampleBuffer: sampleBuffer, orientation: .up)
      try landmarker.detectAsync(image: mpImage, timestampInMilliseconds: Int(monotonicMs))
    } catch {
      DispatchQueue.main.async {
        self.onError("FRAME_PROCESSING_ERROR", error.localizedDescription)
      }
    }
  }
}

extension FaceLandmarkerController: FaceLandmarkerLiveStreamDelegate {
  func faceLandmarker(
    _ faceLandmarker: FaceLandmarker,
    didFinishDetection result: FaceLandmarkerResult?,
    timestampInMilliseconds: Int,
    error: Error?
  ) {
    if let error = error {
      DispatchQueue.main.async {
        self.onError("MEDIAPIPE_ERROR", error.localizedDescription)
      }
      return
    }

    let nowMs = Int64(Date().timeIntervalSince1970 * 1000.0)
    let packet: [String: Any]
    if let result = result {
      packet = FeaturePacketMapper.toPacket(result: result, timestampMs: nowMs)
    } else {
      packet = FeaturePacketMapper.emptyPacket(timestampMs: nowMs)
    }

    DispatchQueue.main.async {
      self.onFeaturePacket(packet)
    }
  }
}
