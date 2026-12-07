import 'dart:math' as math;

import '../models/calibration_profile.dart';
import '../models/gaze_point.dart';
import '../models/gaze_tracker_config.dart';
import '../models/raw_face_features.dart';
import '../models/tracking_state.dart';
import 'confidence_estimator.dart';
import 'feature_engineering.dart';
import 'one_euro_filter.dart';
import 'ridge_calibrator.dart';

double _clamp01(double v) => v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);

/// Core stateful v3 engine that converts [RawFaceFeatures] into calibrated,
/// One-Euro-smoothed, blink-onset-guarded, and posture-drift-guarded [GazePoint]s.
class GazeEngine {
  GazeEngine({
    GazeTrackerConfig config = const GazeTrackerConfig(),
    CalibrationProfile? profile,
  })  : _config = config,
        _profile = profile,
        _filter = OneEuroFilter2D(
          minCutoff: config.smoothingMinCutoff,
          beta: config.smoothingBeta,
          dCutoff: config.smoothingDCutoff,
        );

  final GazeTrackerConfig _config;
  CalibrationProfile? _profile;
  final OneEuroFilter2D _filter;

  double _lastValidX = 0.5;
  double _lastValidY = 0.5;
  (double, double)? _preBlinkAnchor;
  double? _prevMaxBlink;
  double? _prevBinoV;
  double? _openAspectBaseline;
  double? _openBlinkBaseline;
  bool _inBlink = false;
  int? _blinkStartTs;
  int _blinkRecoveryStreak = 0;
  int? _blinkRecoveryStartTs;
  int? _squintEscapeStartTs;
  bool _needsReentrySettle = false;
  int _reentryValidStreak = 0;
  int? _driftStartTs;
  bool _inPostureDrift = false;
  String? _lastDriftReason;

  GazeTrackerConfig get config => _config;
  CalibrationProfile? get profile => _profile;
  bool get isCalibrated => _profile != null;
  String? get lastDriftReason => _lastDriftReason;

  void setProfile(CalibrationProfile? profile) {
    _profile = profile;
    resetFilter();
  }

  void resetFilter() {
    _filter.reset();
    _preBlinkAnchor = null;
    _prevMaxBlink = null;
    _prevBinoV = null;
    _openAspectBaseline = null;
    _openBlinkBaseline = null;
    _inBlink = false;
    _blinkStartTs = null;
    _blinkRecoveryStreak = 0;
    _blinkRecoveryStartTs = null;
    _squintEscapeStartTs = null;
    _needsReentrySettle = false;
    _reentryValidStreak = 0;
    _driftStartTs = null;
    _inPostureDrift = false;
    _lastDriftReason = null;
  }

  void _onTrackingInterrupted() {
    _filter.reset();
    _inBlink = false;
    _blinkStartTs = null;
    _blinkRecoveryStreak = 0;
    _blinkRecoveryStartTs = null;
    _squintEscapeStartTs = null;
    _prevMaxBlink = null;
    _prevBinoV = null;
    _driftStartTs = null;
    if (_config.reentrySettleFrames > 1) {
      _needsReentrySettle = true;
      _reentryValidStreak = 0;
    }
  }

  GazePoint processFrame(RawFaceFeatures raw) {
    final ts = raw.timestampMs;

    if (!raw.faceDetected) {
      _onTrackingInterrupted();
      return GazePoint(
        x: _lastValidX,
        y: _lastValidY,
        confidence: 0.0,
        timestamp: ts,
        state: TrackingState.noFaceDetected,
      );
    }

    final extracted = extractFeatures(raw);

    if (math.min(extracted.eye1Width, extracted.eye2Width) < _config.minEyeWidth) {
      _onTrackingInterrupted();
      return GazePoint(
        x: _lastValidX,
        y: _lastValidY,
        confidence: 0.0,
        timestamp: ts,
        state: TrackingState.lowLightOrOccluded,
      );
    }

    final maxBlink = math.max(raw.eyeBlinkLeft, raw.eyeBlinkRight);
    final minAspect = math.min(extracted.eye1AspectRatio, extracted.eye2AspectRatio);
    final currBinoV = extracted.vector[1];
    final prevBlink = _prevMaxBlink;
    final prevBinoV = _prevBinoV;
    _prevMaxBlink = maxBlink;
    _prevBinoV = currBinoV;

    if (!_inBlink) {
      if (isBlinking(
        raw,
        extracted,
        _config,
        prevMaxBlink: prevBlink,
        openAspectBaseline: _openAspectBaseline,
      )) {
        _inBlink = true;
        _blinkStartTs = ts;
        _blinkRecoveryStreak = 0;
        _blinkRecoveryStartTs = null;
        _squintEscapeStartTs = null;
        if (_preBlinkAnchor != null) {
          _lastValidX = _preBlinkAnchor!.$1;
          _lastValidY = _preBlinkAnchor!.$2;
        }
        return GazePoint(
          x: _lastValidX,
          y: _lastValidY,
          confidence: 0.25,
          timestamp: ts,
          state: TrackingState.blinking,
        );
      }
    } else {
      var cleared = isBlinkCleared(
        raw,
        extracted,
        _config,
        prevMaxBlink: prevBlink,
        openAspectBaseline: _openAspectBaseline,
        openBlinkBaseline: _openBlinkBaseline,
        prevBinoV: prevBinoV,
      );
      if (!cleared) {
        final mildOpen = maxBlink < _config.blinkExitThreshold &&
            minAspect >= _config.minEyeAspectRatio &&
            (_openAspectBaseline == null ||
                minAspect >= _openAspectBaseline! * 0.70);
        if (mildOpen) {
          _squintEscapeStartTs ??= ts;
          if (ts - _squintEscapeStartTs! >= 400) {
            cleared = true;
          }
        } else {
          _squintEscapeStartTs = null;
        }
      }

      if (cleared) {
        if (_blinkRecoveryStreak == 0) {
          _blinkRecoveryStartTs = ts;
        }
        _blinkRecoveryStreak++;
        final recoveryElapsedMs = ts - (_blinkRecoveryStartTs ?? ts);
        if (_blinkRecoveryStreak >= math.max(1, _config.blinkRecoveryFrames) &&
            recoveryElapsedMs >= _config.blinkRecoveryMinMs) {
          _inBlink = false;
          _blinkStartTs = null;
          _blinkRecoveryStreak = 0;
          _blinkRecoveryStartTs = null;
          _squintEscapeStartTs = null;
          _filter.reanchor(_lastValidX, _lastValidY, math.max(0, ts - 33));
        } else {
          return GazePoint(
            x: _lastValidX,
            y: _lastValidY,
            confidence: 0.25,
            timestamp: ts,
            state: TrackingState.blinking,
          );
        }
      } else {
        _blinkRecoveryStreak = 0;
        _blinkRecoveryStartTs = null;
        final heldMs = ts - (_blinkStartTs ?? ts);
        final blinkConf = heldMs <= _config.maxBlinkHoldMs ? 0.25 : 0.05;
        return GazePoint(
          x: _lastValidX,
          y: _lastValidY,
          confidence: blinkConf,
          timestamp: ts,
          state: TrackingState.blinking,
        );
      }
    }

    if (_needsReentrySettle) {
      _reentryValidStreak++;
      if (_reentryValidStreak < _config.reentrySettleFrames) {
        return GazePoint(
          x: _lastValidX,
          y: _lastValidY,
          confidence: 0.20,
          timestamp: ts,
          state: TrackingState.lowLightOrOccluded,
        );
      }
      _needsReentrySettle = false;
      _filter.reset();
    }

    if (_profile == null) {
      final rawX = _clamp01(extracted.vector[0]);
      final rawY = _clamp01(0.5 + extracted.vector[1] * 2.5);
      final (fx, fy) = _filter.filter(rawX, rawY, ts);
      final sx = _clamp01(fx);
      final sy = _clamp01(fy);
      _lastValidX = sx;
      _lastValidY = sy;
      _updateOpenEyeBaseline(maxBlink, minAspect, sx, sy);

      final conf = estimateConfidence(
        raw: raw,
        features: extracted,
        profile: null,
        config: _config,
      );
      return GazePoint(
        x: sx,
        y: sy,
        confidence: conf,
        timestamp: ts,
        state: TrackingState.uncalibrated,
      );
    }

    final (driftRatio, reason) = computePostureDrift(
      raw: raw,
      features: extracted,
      profile: _profile!,
      config: _config,
    );
    if (_inPostureDrift) {
      if (driftRatio < 0.85) {
        _inPostureDrift = false;
        _driftStartTs = null;
        _lastDriftReason = null;
      } else if (reason != null) {
        _lastDriftReason = reason;
      }
    } else {
      if (driftRatio >= 1.6) {
        _inPostureDrift = true;
        _lastDriftReason = reason;
      } else if (driftRatio >= 1.0) {
        if (_driftStartTs == null) {
          _driftStartTs = ts;
        } else if (ts - _driftStartTs! >= _config.postureDriftSustainMs) {
          _inPostureDrift = true;
          _lastDriftReason = reason;
        }
      } else {
        _driftStartTs = null;
        _lastDriftReason = null;
      }
    }

    final (predX, predY) = predictFromProfile(_profile!, extracted.vector);
    final (fx, fy) = _filter.filter(_clamp01(predX), _clamp01(predY), ts);
    final sx = _clamp01(fx);
    final sy = _clamp01(fy);
    _lastValidX = sx;
    _lastValidY = sy;
    _updateOpenEyeBaseline(maxBlink, minAspect, sx, sy);

    final conf = estimateConfidence(
      raw: raw,
      features: extracted,
      profile: _profile,
      config: _config,
    );

    if (_inPostureDrift) {
      return GazePoint(
        x: sx,
        y: sy,
        confidence: math.min(conf, 0.25),
        timestamp: ts,
        state: TrackingState.postureDrift,
      );
    }

    return GazePoint(
      x: sx,
      y: sy,
      confidence: conf,
      timestamp: ts,
      state: TrackingState.tracking,
    );
  }

  void _updateOpenEyeBaseline(
    double maxBlink,
    double minAspect,
    double sx,
    double sy,
  ) {
    if (maxBlink < 0.22 && minAspect >= _config.minEyeAspectRatio) {
      _preBlinkAnchor = (sx, sy);
      if (_openAspectBaseline == null) {
        _openAspectBaseline = minAspect;
        _openBlinkBaseline = maxBlink;
      } else {
        _openAspectBaseline = 0.95 * _openAspectBaseline! + 0.05 * minAspect;
        _openBlinkBaseline = 0.95 * _openBlinkBaseline! + 0.05 * maxBlink;
      }
    }
  }
}
