import 'dart:async';
import 'dart:math' as math;

import 'eye_gaze_tracker.dart';
import 'models/calibration_report.dart';
import 'models/gaze_point.dart';
import 'models/gaze_tracker_config.dart';
import 'models/tracking_state.dart';

/// Drop-in mock [EyeGazeTracker] for Flutter emulator/simulator development.
///
/// Allows the Flutter developer to build and test the virtual keyboard,
/// dwell-time selection, and calibration UI without a live physical camera.
class MockEyeGazeTracker implements EyeGazeTracker {
  MockEyeGazeTracker({
    this.simulatedNoise = 0.008,
  });

  final double simulatedNoise;
  final math.Random _rng = math.Random(42);
  final StreamController<GazePoint> _gazeController =
      StreamController<GazePoint>.broadcast();
  final StreamController<TrackingState> _stateController =
      StreamController<TrackingState>.broadcast();

  GazeTrackerConfig _config = const GazeTrackerConfig();
  Timer? _timer;
  bool _calibrated = false;
  bool _paused = false;
  double _targetX = 0.5;
  double _targetY = 0.5;
  bool _autoSweep = true;
  int _tick = 0;

  @override
  bool get isCalibrated => _calibrated;

  @override
  String? get lastDriftReason => null;

  @override
  Stream<GazePoint> get gazeStream => _gazeController.stream;

  @override
  Stream<TrackingState> get stateStream => _stateController.stream;

  /// Manually steer the mock gaze cursor (e.g., from pointer/mouse hover on desktop/emulator).
  void setSimulatedTarget(double normalizedX, double normalizedY) {
    _autoSweep = false;
    _targetX = normalizedX.clamp(0.0, 1.0);
    _targetY = normalizedY.clamp(0.0, 1.0);
  }

  /// Resume gentle automatic figure-8 cursor motion.
  void enableAutoSweep() {
    _autoSweep = true;
  }

  @override
  Future<void> initialize([
    GazeTrackerConfig config = const GazeTrackerConfig(),
  ]) async {
    _config = config;
    _stateController.add(
      _calibrated ? TrackingState.tracking : TrackingState.uncalibrated,
    );
  }

  @override
  Future<void> start() async {
    _paused = false;
    _timer?.cancel();
    final periodMs = (1000 / math.max(1, _config.targetFps)).round();
    _timer = Timer.periodic(Duration(milliseconds: periodMs), (_) {
      if (_paused || _gazeController.isClosed) return;
      _tick++;
      if (_autoSweep) {
        final t = _tick * 0.04;
        _targetX = 0.5 + 0.35 * math.sin(t);
        _targetY = 0.5 + 0.30 * math.sin(t * 2.0) * 0.5;
      }
      final nx = (_targetX + (_rng.nextDouble() - 0.5) * simulatedNoise).clamp(0.0, 1.0);
      final ny = (_targetY + (_rng.nextDouble() - 0.5) * simulatedNoise).clamp(0.0, 1.0);
      _gazeController.add(
        GazePoint(
          x: nx,
          y: ny,
          confidence: _calibrated ? 0.94 : 0.35,
          timestamp: DateTime.now().millisecondsSinceEpoch,
          state: _calibrated ? TrackingState.tracking : TrackingState.uncalibrated,
        ),
      );
    });
  }

  @override
  Future<void> pause() async {
    _paused = true;
  }

  @override
  Future<void> resume() async {
    _paused = false;
  }

  @override
  Future<void> stop() async {
    _timer?.cancel();
    _timer = null;
  }

  @override
  Future<void> dispose() async {
    await stop();
    await _gazeController.close();
    await _stateController.close();
  }

  @override
  Future<void> beginCalibration() async {}

  @override
  Future<bool> captureCalibrationPoint({
    required double targetX,
    required double targetY,
    Duration settleDuration = const Duration(milliseconds: 150),
    Duration captureDuration = const Duration(milliseconds: 250),
    int minValidFrames = 8,
  }) async {
    await Future<void>.delayed(settleDuration + captureDuration);
    return true;
  }

  @override
  Future<CalibrationReport> completeCalibration({
    Map<String, dynamic> metadata = const <String, dynamic>{},
  }) async {
    _calibrated = true;
    _stateController.add(TrackingState.tracking);
    return const CalibrationReport(
      isAcceptable: true,
      meanNormalizedError: 0.015,
      horizontalError: 0.011,
      verticalError: 0.012,
      validSamplesUsed: 108,
      selectedLambdaX: 1.0,
      selectedLambdaY: 1.0,
    );
  }

  @override
  String? exportCalibrationProfile() =>
      _calibrated ? '{"mock":true,"version":3}' : null;

  @override
  Future<void> importCalibrationProfile(String profileJson) async {
    _calibrated = true;
    _stateController.add(TrackingState.tracking);
  }
}
