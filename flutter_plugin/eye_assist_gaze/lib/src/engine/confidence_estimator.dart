import 'dart:math' as math;

import '../models/calibration_profile.dart';
import '../models/gaze_tracker_config.dart';
import '../models/raw_face_features.dart';
import 'feature_engineering.dart';

double _clamp(double value, [double lo = 0.0, double hi = 1.0]) {
  if (value < lo) return lo;
  if (value > hi) return hi;
  return value;
}

/// Returns true if static closure, rapid blink onset, or sharp eye-height drop is detected.
bool isBlinking(
  RawFaceFeatures raw,
  ExtractedFeatures features,
  GazeTrackerConfig config, {
  double? prevMaxBlink,
  double? openAspectBaseline,
}) {
  final maxBlink = math.max(raw.eyeBlinkLeft, raw.eyeBlinkRight);
  final minAspect = math.min(features.eye1AspectRatio, features.eye2AspectRatio);

  if (maxBlink >= config.blinkThreshold || minAspect < config.minEyeAspectRatio) {
    return true;
  }

  if (prevMaxBlink != null) {
    final blinkDelta = maxBlink - prevMaxBlink;
    if (blinkDelta >= config.blinkOnsetDelta &&
        maxBlink >= config.blinkOnsetMinLevel) {
      return true;
    }
  }

  if (openAspectBaseline != null &&
      minAspect < openAspectBaseline * config.blinkAspectDropRatio) {
    return true;
  }

  return false;
}

/// Returns true only when eyes have reliably reopened and iris vertical motion stabilized.
bool isBlinkCleared(
  RawFaceFeatures raw,
  ExtractedFeatures features,
  GazeTrackerConfig config, {
  double? prevMaxBlink,
  double? openAspectBaseline,
  double? openBlinkBaseline,
  double? prevBinoV,
}) {
  final maxBlink = math.max(raw.eyeBlinkLeft, raw.eyeBlinkRight);
  final minAspect = math.min(features.eye1AspectRatio, features.eye2AspectRatio);

  var exitBlinkCap = config.blinkExitThreshold;
  if (openBlinkBaseline != null) {
    exitBlinkCap = math.min(exitBlinkCap, openBlinkBaseline + 0.08);
  }

  if (maxBlink >= exitBlinkCap) return false;
  if (minAspect < config.minEyeAspectRatio) return false;
  if (openAspectBaseline != null &&
      minAspect < openAspectBaseline * config.blinkAspectExitRatio) {
    return false;
  }
  if (prevMaxBlink != null) {
    final blinkDelta = maxBlink - prevMaxBlink;
    if (blinkDelta >= config.blinkOnsetDelta &&
        maxBlink >= config.blinkOnsetMinLevel) {
      return false;
    }
  }
  if (prevBinoV != null &&
      (features.vector[1] - prevBinoV).abs() > config.blinkRecoveryMaxVDelta) {
    return false;
  }
  return true;
}

/// Compute jaw-free upper-cranium posture drift ratio relative to calibration.
///
/// Mirrors `python_prototype/eye_assist_gaze/confidence.py` identically.
(double, String?) computePostureDrift({
  required RawFaceFeatures raw,
  required ExtractedFeatures features,
  required CalibrationProfile profile,
  required GazeTrackerConfig config,
}) {
  final posLimit = math.max(config.maxFacePositionDrift, 1e-3);
  final scaleLimit = math.max(config.maxDistanceScaleDrift, 1e-3);
  final angleLimit = math.max(config.maxHeadPoseDriftRad, 1e-3);

  final dxRatio =
      (features.faceCenterX - profile.neutralFaceCenterX).abs() / posLimit;
  final dyRatio =
      (features.faceCenterY - profile.neutralFaceCenterY).abs() / posLimit;
  final iodRel = (features.interOcularDist - profile.neutralInterOcular).abs() /
      math.max(profile.neutralInterOcular, 1e-3);
  final scaleRatio = iodRel / scaleLimit;

  final dyaw = raw.headYaw - profile.neutralHeadYaw;
  final droll = features.upperFaceRoll - profile.neutralHeadRoll;
  final angleDiff = math.sqrt(dyaw * dyaw + droll * droll);
  final angleRatio = angleDiff / angleLimit;

  final maxRatio = math.max(
    math.max(dxRatio, dyRatio),
    math.max(scaleRatio, angleRatio),
  );
  if (maxRatio < 1.0) {
    return (maxRatio, null);
  }

  final String reason;
  if (scaleRatio == maxRatio) {
    reason =
        'Camera distance changed significantly — return to calibrated distance or recalibrate.';
  } else if (dxRatio >= dyRatio && dxRatio == maxRatio) {
    reason =
        'Head shifted horizontally from calibrated zone — center yourself or recalibrate.';
  } else if (dyRatio == maxRatio) {
    reason =
        'Head height shifted from calibrated zone — return to calibrated posture or recalibrate.';
  } else {
    reason =
        'Head angle rotated outside calibrated zone — face screen or recalibrate.';
  }
  return (maxRatio, reason);
}

/// Deterministic composite tracking confidence score in [0.0, 1.0].
double estimateConfidence({
  required RawFaceFeatures raw,
  required ExtractedFeatures features,
  required CalibrationProfile? profile,
  required GazeTrackerConfig config,
}) {
  if (!raw.faceDetected) return 0.0;

  final minW = math.min(features.eye1Width, features.eye2Width);
  if (minW < config.minEyeWidth) return 0.0;

  final visibilityScore = _clamp(minW / (2.5 * config.minEyeWidth));

  final maxBlink = math.max(raw.eyeBlinkLeft, raw.eyeBlinkRight);
  final opennessScore =
      _clamp(1.0 - (maxBlink / math.max(config.blinkThreshold, 1e-3)) * 0.65);

  final disagreement = math.sqrt(
    features.eyeHDisagreement * features.eyeHDisagreement +
        features.eyeVDisagreement * features.eyeVDisagreement,
  );
  final consistencyScore =
      _clamp(1.0 - math.max(0.0, disagreement - 0.12) / 0.35);

  if (profile == null) {
    return _clamp(0.4 * visibilityScore * opennessScore * consistencyScore);
  }

  final (driftRatio, _) = computePostureDrift(
    raw: raw,
    features: features,
    profile: profile,
    config: config,
  );
  final postureScore = _clamp(1.0 - math.max(0.0, driftRatio - 0.35) / 0.95);
  final calScore = _clamp(1.0 - profile.cvMeanError * 2.0, 0.35, 1.0);

  final composite = 0.20 * visibilityScore +
      0.25 * opennessScore +
      0.15 * consistencyScore +
      0.30 * postureScore +
      0.10 * calScore;

  final gate = math.min(visibilityScore, postureScore);
  return _clamp(composite * (0.35 + 0.65 * gate));
}
