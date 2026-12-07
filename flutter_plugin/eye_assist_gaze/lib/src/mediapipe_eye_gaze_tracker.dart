import 'dart:async';

import 'package:flutter/services.dart';

import 'engine/gaze_engine.dart';
import 'engine/ridge_calibrator.dart';
import 'eye_gaze_tracker.dart';
import 'models/calibration_profile.dart';
import 'models/calibration_report.dart';
import 'models/gaze_point.dart';
import 'models/gaze_tracker_config.dart';
import 'models/raw_face_features.dart';
import 'models/tracking_state.dart';

/// Production on-device [EyeGazeTracker] backed by native Android/iOS
/// MediaPipe Face Landmarker over Flutter platform channels.
class MediaPipeEyeGazeTracker implements EyeGazeTracker {
  MediaPipeEyeGazeTracker({
    MethodChannel? methodChannel,
    EventChannel? eventChannel,
  })  : _methodChannel =
            methodChannel ?? const MethodChannel('com.eyeassist.gaze/methods'),
        _eventChannel =
            eventChannel ?? const EventChannel('com.eyeassist.gaze/features');

  final MethodChannel _methodChannel;
  final EventChannel _eventChannel;

  GazeTrackerConfig _config = const GazeTrackerConfig();
  late GazeEngine _engine = GazeEngine(config: _config);
  final RidgeCalibrator _calibrator = RidgeCalibrator();

  final StreamController<GazePoint> _gazeController =
      StreamController<GazePoint>.broadcast();
  final StreamController<TrackingState> _stateController =
      StreamController<TrackingState>.broadcast();

  StreamSubscription<dynamic>? _nativeSubscription;
  TrackingState _currentState = TrackingState.uninitialized;

  // Active calibration capture buffer
  List<RawFaceFeatures>? _captureBuffer;

  @override
  bool get isCalibrated => _engine.isCalibrated;

  @override
  String? get lastDriftReason => _engine.lastDriftReason;

  @override
  Stream<GazePoint> get gazeStream => _gazeController.stream;

  @override
  Stream<TrackingState> get stateStream => _stateController.stream;

  void _emitState(TrackingState next) {
    if (_currentState != next && !_stateController.isClosed) {
      _currentState = next;
      _stateController.add(next);
    }
  }

  @override
  Future<void> initialize([
    GazeTrackerConfig config = const GazeTrackerConfig(),
  ]) async {
    _config = config;
    final previousProfile = _engine.profile;
    _engine = GazeEngine(config: config, profile: previousProfile);

    await _methodChannel.invokeMethod<void>('initialize', config.toNativeMap());
    _emitState(
      isCalibrated ? TrackingState.tracking : TrackingState.uncalibrated,
    );
  }

  @override
  Future<void> start() async {
    // Attach EventChannel listener BEFORE starting native camera so initial frames
    // and immediate startup error callbacks are never dropped.
    _nativeSubscription ??= _eventChannel.receiveBroadcastStream().listen(
      _onNativeEvent,
      onError: (Object error) {
        _emitState(TrackingState.error);
      },
    );
    try {
      await _methodChannel.invokeMethod<void>('start');
    } catch (e) {
      await _nativeSubscription?.cancel();
      _nativeSubscription = null;
      _emitState(TrackingState.error);
      rethrow;
    }
  }

  @override
  Future<void> pause() async {
    await _methodChannel.invokeMethod<void>('pause');
  }

  @override
  Future<void> resume() async {
    _engine.resetFilter();
    await _methodChannel.invokeMethod<void>('resume');
  }

  @override
  Future<void> stop() async {
    await _nativeSubscription?.cancel();
    _nativeSubscription = null;
    await _methodChannel.invokeMethod<void>('stop');
  }

  @override
  Future<void> dispose() async {
    await stop();
    await _methodChannel.invokeMethod<void>('dispose');
    await _gazeController.close();
    await _stateController.close();
  }

  void _onNativeEvent(dynamic event) {
    if (event is! Map<Object?, Object?>) return;
    final raw = RawFaceFeatures.fromMap(event);

    // Feed active calibration capture window if running
    _captureBuffer?.add(raw);

    final gaze = _engine.processFrame(raw);
    _emitState(gaze.state);
    if (!_gazeController.isClosed) {
      _gazeController.add(gaze);
    }
  }

  @override
  Future<void> beginCalibration() async {
    _calibrator.reset();
    _captureBuffer = null;
  }

  @override
  Future<bool> captureCalibrationPoint({
    required double targetX,
    required double targetY,
    Duration settleDuration = const Duration(milliseconds: 350),
    Duration captureDuration = const Duration(milliseconds: 1000),
    int minValidFrames = 8,
  }) async {
    // Allow user's saccade to settle onto the calibration target
    await Future<void>.delayed(settleDuration);

    final buffer = <RawFaceFeatures>[];
    _captureBuffer = buffer;
    await Future<void>.delayed(captureDuration);
    _captureBuffer = null;

    final validCount = _calibrator.addTargetFrames(
      targetX: targetX,
      targetY: targetY,
      rawFrames: buffer,
      blinkThreshold: _config.blinkThreshold,
      minEyeWidth: _config.minEyeWidth,
      minEyeAspectRatio: _config.minEyeAspectRatio,
    );
    return validCount >= minValidFrames;
  }

  @override
  Future<CalibrationReport> completeCalibration({
    Map<String, dynamic> metadata = const <String, dynamic>{},
  }) async {
    final (profile, report) = _calibrator.fit(metadata: metadata);
    _engine.setProfile(profile);
    _emitState(TrackingState.tracking);
    return report;
  }

  @override
  String? exportCalibrationProfile() => _engine.profile?.toJson();

  @override
  Future<void> importCalibrationProfile(String profileJson) async {
    final profile = CalibrationProfile.fromJson(profileJson);
    _engine.setProfile(profile);
    _emitState(TrackingState.tracking);
  }
}
