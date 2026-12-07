import 'dart:math' as math;

import '../models/raw_face_features.dart';

const int kGazeFeatureDim = 6;
const double _kEps = 1e-6;

/// Engineered 6-dimensional v3 binocular gaze feature vector plus diagnostics.
class ExtractedFeatures {
  const ExtractedFeatures({
    required this.vector,
    required this.eye1Width,
    required this.eye2Width,
    required this.eye1AspectRatio,
    required this.eye2AspectRatio,
    required this.faceCenterX,
    required this.faceCenterY,
    required this.upperFaceRoll,
    required this.interOcularDist,
    required this.eyeHDisagreement,
    required this.eyeVDisagreement,
  });

  final List<double> vector;
  final double eye1Width;
  final double eye2Width;
  final double eye1AspectRatio;
  final double eye2AspectRatio;
  final double faceCenterX;
  final double faceCenterY;
  final double upperFaceRoll;
  final double interOcularDist;
  final double eyeHDisagreement;
  final double eyeVDisagreement;
}

double _hypot(double dx, double dy) => math.sqrt(dx * dx + dy * dy);
double _clamp01(double v) => v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);

/// Transform [RawFaceFeatures] into the canonical 6-dimensional v3 binocular vector.
///
/// Mirrors `python_prototype/eye_assist_gaze/feature_engineering.py` identically.
ExtractedFeatures extractFeatures(RawFaceFeatures raw) {
  final dx1 = raw.eye1InnerX - raw.eye1OuterX;
  final dy1 = raw.eye1InnerY - raw.eye1OuterY;
  final eye1Width = _hypot(dx1, dy1);
  final safeW1 = math.max(eye1Width, _kEps);
  final ux1 = dx1 / safeW1;
  final uy1 = dy1 / safeW1;
  final vx1 = -uy1;
  final vy1 = ux1;

  final dx2 = raw.eye2OuterX - raw.eye2InnerX;
  final dy2 = raw.eye2OuterY - raw.eye2InnerY;
  final eye2Width = _hypot(dx2, dy2);
  final safeW2 = math.max(eye2Width, _kEps);
  final ux2 = dx2 / safeW2;
  final uy2 = dy2 / safeW2;
  final vx2 = -uy2;
  final vy2 = ux2;

  final eye1Height = _hypot(
    raw.eye1LowerX - raw.eye1UpperX,
    raw.eye1LowerY - raw.eye1UpperY,
  );
  final eye2Height = _hypot(
    raw.eye2LowerX - raw.eye2UpperX,
    raw.eye2LowerY - raw.eye2UpperY,
  );

  final eye1MidX = 0.5 * (raw.eye1OuterX + raw.eye1InnerX);
  final eye1MidY = 0.5 * (raw.eye1OuterY + raw.eye1InnerY);
  final eye2MidX = 0.5 * (raw.eye2InnerX + raw.eye2OuterX);
  final eye2MidY = 0.5 * (raw.eye2InnerY + raw.eye2OuterY);

  final eye1U = ((raw.eye1IrisX - raw.eye1OuterX) * ux1 +
          (raw.eye1IrisY - raw.eye1OuterY) * uy1) /
      safeW1;
  final eye1V = ((raw.eye1IrisX - eye1MidX) * vx1 +
          (raw.eye1IrisY - eye1MidY) * vy1) /
      safeW1;

  final eye2U = ((raw.eye2IrisX - raw.eye2InnerX) * ux2 +
          (raw.eye2IrisY - raw.eye2InnerY) * uy2) /
      safeW2;
  final eye2V = ((raw.eye2IrisX - eye2MidX) * vx2 +
          (raw.eye2IrisY - eye2MidY) * vy2) /
      safeW2;

  final bsLeftH = raw.eyeLookOutLeft - raw.eyeLookInLeft;
  final bsLeftV = raw.eyeLookDownLeft - raw.eyeLookUpLeft;
  final bsRightH = raw.eyeLookInRight - raw.eyeLookOutRight;
  final bsRightV = raw.eyeLookDownRight - raw.eyeLookUpRight;

  final q1 = safeW1 * math.max(0.20, 1.0 - _clamp01(raw.eyeBlinkLeft));
  final q2 = safeW2 * math.max(0.20, 1.0 - _clamp01(raw.eyeBlinkRight));
  final qSum = math.max(q1 + q2, _kEps);

  final binoU = (q1 * eye1U + q2 * eye2U) / qSum;
  final binoV = (q1 * eye1V + q2 * eye2V) / qSum;
  final binoBsH = (q1 * bsLeftH + q2 * bsRightH) / qSum;
  final binoBsV = (q1 * bsLeftV + q2 * bsRightV) / qSum;

  final faceCenterX = 0.5 * (raw.eye1OuterX + raw.eye2OuterX);
  final faceCenterY = 0.5 * (raw.eye1OuterY + raw.eye2OuterY);
  final outerDx = raw.eye2OuterX - raw.eye1OuterX;
  final outerDy = raw.eye2OuterY - raw.eye1OuterY;
  final interOcularDist = _hypot(outerDx, outerDy);
  final upperFaceRoll = math.atan2(outerDy, math.max(outerDx, _kEps));

  return ExtractedFeatures(
    vector: <double>[
      binoU,
      binoV,
      binoBsH,
      binoBsV,
      raw.headYaw,
      upperFaceRoll,
    ],
    eye1Width: eye1Width,
    eye2Width: eye2Width,
    eye1AspectRatio: eye1Height / safeW1,
    eye2AspectRatio: eye2Height / safeW2,
    faceCenterX: faceCenterX,
    faceCenterY: faceCenterY,
    upperFaceRoll: upperFaceRoll,
    interOcularDist: interOcularDist,
    eyeHDisagreement: (eye1U - eye2U).abs(),
    eyeVDisagreement: (eye1V - eye2V).abs(),
  );
}
