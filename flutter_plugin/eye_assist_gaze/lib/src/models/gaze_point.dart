import 'tracking_state.dart';

/// Normalized screen gaze estimate matching EyeAssist's public JSON contract.
class GazePoint {
  const GazePoint({
    required this.x,
    required this.y,
    required this.confidence,
    required this.timestamp,
    this.state = TrackingState.tracking,
  });

  /// Normalized horizontal screen position in [0.0, 1.0].
  final double x;

  /// Normalized vertical screen position in [0.0, 1.0].
  final double y;

  /// Tracking reliability score in [0.0, 1.0].
  final double confidence;

  /// Unix epoch timestamp in milliseconds.
  final int timestamp;

  /// Diagnostic tracking status (not emitted in the minimal JSON contract).
  final TrackingState state;

  /// Exact JSON contract expected by Flutter/Backend consumers:
  /// { "x": 0.65, "y": 0.32, "confidence": 0.91, "timestamp": 1765000000 }
  Map<String, dynamic> toJson() => <String, dynamic>{
        'x': double.parse(x.toStringAsFixed(6)),
        'y': double.parse(y.toStringAsFixed(6)),
        'confidence': double.parse(confidence.toStringAsFixed(6)),
        'timestamp': timestamp,
      };

  factory GazePoint.fromJson(
    Map<String, dynamic> json, {
    TrackingState state = TrackingState.tracking,
  }) {
    return GazePoint(
      x: (json['x'] as num).toDouble(),
      y: (json['y'] as num).toDouble(),
      confidence: (json['confidence'] as num).toDouble(),
      timestamp: (json['timestamp'] as num).toInt(),
      state: state,
    );
  }

  @override
  String toString() =>
      'GazePoint(x: ${x.toStringAsFixed(3)}, y: ${y.toStringAsFixed(3)}, '
      'confidence: ${confidence.toStringAsFixed(2)}, state: ${state.wireValue}, '
      'timestamp: $timestamp)';
}
