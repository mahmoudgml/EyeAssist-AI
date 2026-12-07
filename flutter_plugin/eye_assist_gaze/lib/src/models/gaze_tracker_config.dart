/// Runtime configuration for camera FPS, One-Euro smoothing, blink onset/recovery,
/// face re-entry settling, posture drift detection, and hardware delegates.
class GazeTrackerConfig {
  const GazeTrackerConfig({
    this.targetFps = 30,
    this.smoothingMinCutoff = 0.45,
    this.smoothingBeta = 0.35,
    this.smoothingDCutoff = 1.0,
    this.blinkThreshold = 0.42,
    this.blinkExitThreshold = 0.25,
    this.blinkOnsetDelta = 0.10,
    this.blinkOnsetMinLevel = 0.26,
    this.blinkAspectDropRatio = 0.58,
    this.blinkAspectExitRatio = 0.85,
    this.blinkRecoveryFrames = 2,
    this.blinkRecoveryMinMs = 15,
    this.blinkRecoveryMaxVDelta = 0.015,
    this.minEyeAspectRatio = 0.11,
    this.maxBlinkHoldMs = 350,
    this.reentrySettleFrames = 3,
    this.postureDriftSustainMs = 1500,
    this.maxFacePositionDrift = 0.14,
    this.maxDistanceScaleDrift = 0.28,
    this.maxHeadPoseDriftRad = 0.35,
    this.minEyeWidth = 0.012,
    this.useGpuDelegate = true,
    this.modelAssetPath = 'face_landmarker.task',
  });

  final int targetFps;
  final double smoothingMinCutoff;
  final double smoothingBeta;
  final double smoothingDCutoff;
  final double blinkThreshold;
  final double blinkExitThreshold;
  final double blinkOnsetDelta;
  final double blinkOnsetMinLevel;
  final double blinkAspectDropRatio;
  final double blinkAspectExitRatio;
  final int blinkRecoveryFrames;
  final int blinkRecoveryMinMs;
  final double blinkRecoveryMaxVDelta;
  final double minEyeAspectRatio;
  final int maxBlinkHoldMs;
  final int reentrySettleFrames;
  final int postureDriftSustainMs;
  final double maxFacePositionDrift;
  final double maxDistanceScaleDrift;
  final double maxHeadPoseDriftRad;
  final double minEyeWidth;
  final bool useGpuDelegate;
  final String modelAssetPath;

  Map<String, dynamic> toNativeMap() => <String, dynamic>{
        'targetFps': targetFps,
        'useGpuDelegate': useGpuDelegate,
        'modelAssetPath': modelAssetPath,
      };
}
