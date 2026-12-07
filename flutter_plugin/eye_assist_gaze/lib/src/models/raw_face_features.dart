/// Compact per-frame facial/eye feature packet emitted from native Android/iOS bridges.
///
/// MediaPipe Face Landmarker (478-point) indices:
///   - Eye 1: outer=33, inner=133, upper=159, lower=145, iris=468
///   - Eye 2: inner=362, outer=263, upper=386, lower=374, iris=473
class RawFaceFeatures {
  const RawFaceFeatures({
    required this.timestampMs,
    this.faceDetected = true,
    this.eye1OuterX = 0.0,
    this.eye1OuterY = 0.0,
    this.eye1InnerX = 0.0,
    this.eye1InnerY = 0.0,
    this.eye1UpperX = 0.0,
    this.eye1UpperY = 0.0,
    this.eye1LowerX = 0.0,
    this.eye1LowerY = 0.0,
    this.eye1IrisX = 0.0,
    this.eye1IrisY = 0.0,
    this.eye2InnerX = 0.0,
    this.eye2InnerY = 0.0,
    this.eye2OuterX = 0.0,
    this.eye2OuterY = 0.0,
    this.eye2UpperX = 0.0,
    this.eye2UpperY = 0.0,
    this.eye2LowerX = 0.0,
    this.eye2LowerY = 0.0,
    this.eye2IrisX = 0.0,
    this.eye2IrisY = 0.0,
    this.eyeBlinkLeft = 0.0,
    this.eyeBlinkRight = 0.0,
    this.eyeLookInLeft = 0.0,
    this.eyeLookOutLeft = 0.0,
    this.eyeLookUpLeft = 0.0,
    this.eyeLookDownLeft = 0.0,
    this.eyeLookInRight = 0.0,
    this.eyeLookOutRight = 0.0,
    this.eyeLookUpRight = 0.0,
    this.eyeLookDownRight = 0.0,
    this.headYaw = 0.0,
    this.headPitch = 0.0,
    this.headRoll = 0.0,
  });

  final int timestampMs;
  final bool faceDetected;

  final double eye1OuterX;
  final double eye1OuterY;
  final double eye1InnerX;
  final double eye1InnerY;
  final double eye1UpperX;
  final double eye1UpperY;
  final double eye1LowerX;
  final double eye1LowerY;
  final double eye1IrisX;
  final double eye1IrisY;

  final double eye2InnerX;
  final double eye2InnerY;
  final double eye2OuterX;
  final double eye2OuterY;
  final double eye2UpperX;
  final double eye2UpperY;
  final double eye2LowerX;
  final double eye2LowerY;
  final double eye2IrisX;
  final double eye2IrisY;

  final double eyeBlinkLeft;
  final double eyeBlinkRight;
  final double eyeLookInLeft;
  final double eyeLookOutLeft;
  final double eyeLookUpLeft;
  final double eyeLookDownLeft;
  final double eyeLookInRight;
  final double eyeLookOutRight;
  final double eyeLookUpRight;
  final double eyeLookDownRight;

  final double headYaw;
  final double headPitch;
  final double headRoll;

  static double _d(Map<Object?, Object?> map, String key) {
    final val = map[key];
    return val is num ? val.toDouble() : 0.0;
  }

  factory RawFaceFeatures.fromMap(Map<Object?, Object?> map) {
    return RawFaceFeatures(
      timestampMs: (map['timestampMs'] as num).toInt(),
      faceDetected: map['faceDetected'] as bool? ?? true,
      eye1OuterX: _d(map, 'eye1OuterX'),
      eye1OuterY: _d(map, 'eye1OuterY'),
      eye1InnerX: _d(map, 'eye1InnerX'),
      eye1InnerY: _d(map, 'eye1InnerY'),
      eye1UpperX: _d(map, 'eye1UpperX'),
      eye1UpperY: _d(map, 'eye1UpperY'),
      eye1LowerX: _d(map, 'eye1LowerX'),
      eye1LowerY: _d(map, 'eye1LowerY'),
      eye1IrisX: _d(map, 'eye1IrisX'),
      eye1IrisY: _d(map, 'eye1IrisY'),
      eye2InnerX: _d(map, 'eye2InnerX'),
      eye2InnerY: _d(map, 'eye2InnerY'),
      eye2OuterX: _d(map, 'eye2OuterX'),
      eye2OuterY: _d(map, 'eye2OuterY'),
      eye2UpperX: _d(map, 'eye2UpperX'),
      eye2UpperY: _d(map, 'eye2UpperY'),
      eye2LowerX: _d(map, 'eye2LowerX'),
      eye2LowerY: _d(map, 'eye2LowerY'),
      eye2IrisX: _d(map, 'eye2IrisX'),
      eye2IrisY: _d(map, 'eye2IrisY'),
      eyeBlinkLeft: _d(map, 'eyeBlinkLeft'),
      eyeBlinkRight: _d(map, 'eyeBlinkRight'),
      eyeLookInLeft: _d(map, 'eyeLookInLeft'),
      eyeLookOutLeft: _d(map, 'eyeLookOutLeft'),
      eyeLookUpLeft: _d(map, 'eyeLookUpLeft'),
      eyeLookDownLeft: _d(map, 'eyeLookDownLeft'),
      eyeLookInRight: _d(map, 'eyeLookInRight'),
      eyeLookOutRight: _d(map, 'eyeLookOutRight'),
      eyeLookUpRight: _d(map, 'eyeLookUpRight'),
      eyeLookDownRight: _d(map, 'eyeLookDownRight'),
      headYaw: _d(map, 'headYaw'),
      headPitch: _d(map, 'headPitch'),
      headRoll: _d(map, 'headRoll'),
    );
  }
}
