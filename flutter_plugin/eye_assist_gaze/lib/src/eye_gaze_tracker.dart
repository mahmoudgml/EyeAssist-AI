import 'models/calibration_report.dart';
import 'models/gaze_point.dart';
import 'models/gaze_tracker_config.dart';
import 'models/tracking_state.dart';

/// Public integration interface for the Flutter Patient Mode application.
///
/// The Flutter developer interacts solely with this contract — never with raw
/// camera frames, MediaPipe landmarks, or calibration regression math.
abstract class EyeGazeTracker {
  /// Prepare camera and native MediaPipe resources.
  Future<void> initialize([GazeTrackerConfig config = const GazeTrackerConfig()]);

  /// Start streaming front-camera frames and producing [GazePoint] estimates.
  Future<void> start();

  /// Pause tracking (e.g., app backgrounded) without discarding calibration.
  Future<void> pause();

  /// Resume tracking after [pause].
  Future<void> resume();

  /// Stop camera streaming cleanly.
  Future<void> stop();

  /// Release all native and Dart resources permanently.
  Future<void> dispose();

  /// Whether a fitted or imported calibration profile is currently active.
  bool get isCalibrated;

  /// Human-readable reason when [TrackingState.postureDrift] is active, or null.
  String? get lastDriftReason;

  /// Continuous stream of normalized screen coordinates {x, y, confidence, timestamp}.
  Stream<GazePoint> get gazeStream;

  /// Stream of tracker lifecycle / health state transitions.
  Stream<TrackingState> get stateStream;

  /// Begin a new calibration session, discarding prior pending samples.
  Future<void> beginCalibration();

  /// Capture frames while the Flutter UI displays a fixation target at normalized
  /// ([targetX], [targetY]) in [0.0, 1.0].
  ///
  /// Returns true if enough valid non-blink frames were captured.
  Future<bool> captureCalibrationPoint({
    required double targetX,
    required double targetY,
    Duration settleDuration = const Duration(milliseconds: 350),
    Duration captureDuration = const Duration(milliseconds: 1000),
    int minValidFrames = 8,
  });

  /// Fit the personalized Ridge Regression model and activate it immediately.
  Future<CalibrationReport> completeCalibration({
    Map<String, dynamic> metadata = const <String, dynamic>{},
  });

  /// Serialize the active calibration profile to JSON for local patient persistence.
  String? exportCalibrationProfile();

  /// Restore a previously saved patient calibration profile JSON string.
  Future<void> importCalibrationProfile(String profileJson);
}
