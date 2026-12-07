import 'dart:math' as math;

import '../models/calibration_profile.dart';
import '../models/calibration_report.dart';
import '../models/raw_face_features.dart';
import 'feature_engineering.dart';
import 'matrix_math.dart';

const List<double> kDefaultLambdaGrid = <double>[
  0.1,
  0.5,
  1.0,
  2.5,
  5.0,
  10.0,
  25.0,
  50.0,
];

const List<double> kFeatureMinStd = <double>[
  0.010,
  0.008,
  0.025,
  0.025,
  0.250,
  0.250,
];

const List<double> kPenaltyMultipliersX = <double>[
  1.0, 4.0, 1.0, 4.0, 12.0, 12.0,
];

const List<double> kPenaltyMultipliersY = <double>[
  4.0, 1.0, 4.0, 1.0, 1000.0, 12.0,
];

class _CalibrationSample {
  const _CalibrationSample({
    required this.targetId,
    required this.targetX,
    required this.targetY,
    required this.features,
    required this.faceCenterX,
    required this.faceCenterY,
    required this.headYaw,
    required this.upperFaceRoll,
    required this.interOcularDist,
  });

  final int targetId;
  final double targetX;
  final double targetY;
  final List<double> features;
  final double faceCenterX;
  final double faceCenterY;
  final double headYaw;
  final double upperFaceRoll;
  final double interOcularDist;
}

/// Predict normalized (x, y) screen coordinates from a fitted [CalibrationProfile].
(double, double) predictFromProfile(
  CalibrationProfile profile,
  List<double> features,
) {
  if (features.length != kGazeFeatureDim) {
    throw ArgumentError('Expected $kGazeFeatureDim features, got ${features.length}.');
  }
  var predX = profile.weightsX[0];
  var predY = profile.weightsY[0];
  for (var i = 0; i < kGazeFeatureDim; i++) {
    final z = (features[i] - profile.featureMean[i]) / profile.featureStd[i];
    predX += profile.weightsX[i + 1] * z;
    predY += profile.weightsY[i + 1] * z;
  }
  return (predX, predY);
}

/// Collects per-target calibration frames and fits a regularized v2 gaze mapper.
///
/// Mirrors `python_prototype/eye_assist_gaze/ridge_calibrator.py` identically.
class RidgeCalibrator {
  RidgeCalibrator({
    this.lambdaGrid = kDefaultLambdaGrid,
    this.acceptableCvError = 0.14,
  });

  final List<double> lambdaGrid;
  final double acceptableCvError;

  final Map<int, List<_CalibrationSample>> _targetGroups =
      <int, List<_CalibrationSample>>{};
  int _nextTargetId = 0;

  int get targetCount => _targetGroups.length;

  void reset() {
    _targetGroups.clear();
    _nextTargetId = 0;
  }

  /// Validate and add frames captured while fixating on ([targetX], [targetY]).
  int addTargetFrames({
    required double targetX,
    required double targetY,
    required List<RawFaceFeatures> rawFrames,
    double blinkThreshold = 0.50,
    double minEyeWidth = 0.012,
    double minEyeAspectRatio = 0.09,
  }) {
    final targetId = _nextTargetId++;
    final samples = <_CalibrationSample>[];

    for (final raw in rawFrames) {
      if (!raw.faceDetected) continue;
      if (raw.eyeBlinkLeft >= blinkThreshold || raw.eyeBlinkRight >= blinkThreshold) {
        continue;
      }
      final extracted = extractFeatures(raw);
      if (extracted.eye1Width < minEyeWidth || extracted.eye2Width < minEyeWidth) {
        continue;
      }
      if (extracted.eye1AspectRatio < minEyeAspectRatio ||
          extracted.eye2AspectRatio < minEyeAspectRatio) {
        continue;
      }
      samples.add(
        _CalibrationSample(
          targetId: targetId,
          targetX: targetX,
          targetY: targetY,
          features: extracted.vector,
          faceCenterX: extracted.faceCenterX,
          faceCenterY: extracted.faceCenterY,
          headYaw: raw.headYaw,
          upperFaceRoll: extracted.upperFaceRoll,
          interOcularDist: extracted.interOcularDist,
        ),
      );
    }

    if (samples.isNotEmpty) {
      _targetGroups[targetId] = samples;
    }
    return samples.length;
  }

  /// Fit X and Y Ridge regressors using Leave-One-Target-Group-Out cross-validation.
  (CalibrationProfile, CalibrationReport) fit({
    Map<String, dynamic> metadata = const <String, dynamic>{},
  }) {
    if (_targetGroups.length < 4) {
      throw StateError(
        'At least 4 distinct calibration targets are required, got ${_targetGroups.length}.',
      );
    }

    final uniqueGroups = _targetGroups.keys.toList()..sort();
    final allSamples = <_CalibrationSample>[];
    for (final gid in uniqueGroups) {
      allSamples.addAll(_filterTargetOutliersMad(_targetGroups[gid]!));
    }

    final xAll = allSamples.map((s) => s.features).toList(growable: false);
    final yxAll = allSamples.map((s) => s.targetX).toList(growable: false);
    final yyAll = allSamples.map((s) => s.targetY).toList(growable: false);
    final groupIds = allSamples.map((s) => s.targetId).toList(growable: false);

    final (bestLambdaX, bestPredsX) = _selectLambdaLogoCv(
      xAll,
      yxAll,
      groupIds,
      uniqueGroups,
      kPenaltyMultipliersX,
    );
    final (bestLambdaY, bestPredsY) = _selectLambdaLogoCv(
      xAll,
      yyAll,
      groupIds,
      uniqueGroups,
      kPenaltyMultipliersY,
    );

    var sumErrX = 0.0;
    var sumErrY = 0.0;
    var sumEuclid = 0.0;

    for (final gid in uniqueGroups) {
      var predXSum = 0.0;
      var trueXSum = 0.0;
      var predYSum = 0.0;
      var trueYSum = 0.0;
      var count = 0;

      for (var i = 0; i < groupIds.length; i++) {
        if (groupIds[i] == gid) {
          predXSum += bestPredsX[i];
          trueXSum += yxAll[i];
          predYSum += bestPredsY[i];
          trueYSum += yyAll[i];
          count++;
        }
      }

      final dx = (predXSum / count) - (trueXSum / count);
      final dy = (predYSum / count) - (trueYSum / count);
      sumErrX += dx.abs();
      sumErrY += dy.abs();
      sumEuclid += math.sqrt(dx * dx + dy * dy);
    }

    final meanErrX = sumErrX / uniqueGroups.length;
    final meanErrY = sumErrY / uniqueGroups.length;
    final meanEuclid = sumEuclid / uniqueGroups.length;

    final (mean, std) = _computeStandardizer(xAll);
    final xStd = _standardize(xAll, mean, std);
    final weightsX = _solveWeightedRidgeUnpenalizedIntercept(
      xStd,
      yxAll,
      bestLambdaX,
      kPenaltyMultipliersX,
    );
    final weightsY = _solveWeightedRidgeUnpenalizedIntercept(
      xStd,
      yyAll,
      bestLambdaY,
      kPenaltyMultipliersY,
    );

    final neutralCx = computeMedian(allSamples.map((s) => s.faceCenterX).toList());
    final neutralCy = computeMedian(allSamples.map((s) => s.faceCenterY).toList());
    final neutralYaw = computeMedian(allSamples.map((s) => s.headYaw).toList());
    final neutralRoll = computeMedian(allSamples.map((s) => s.upperFaceRoll).toList());
    final neutralIod = computeMedian(allSamples.map((s) => s.interOcularDist).toList());

    final isAcceptable = meanEuclid <= acceptableCvError;
    final warning = isAcceptable
        ? null
        : 'Calibration CV error (${meanEuclid.toStringAsFixed(3)}) exceeded threshold '
            '(${acceptableCvError.toStringAsFixed(3)}). Consider recalibrating with steadier '
            'focus and better frontal lighting.';

    final profile = CalibrationProfile(
      version: kCurrentProfileVersion,
      featureMean: mean,
      featureStd: std,
      weightsX: weightsX,
      weightsY: weightsY,
      neutralFaceCenterX: neutralCx,
      neutralFaceCenterY: neutralCy,
      neutralHeadYaw: neutralYaw,
      neutralHeadRoll: neutralRoll,
      neutralInterOcular: neutralIod,
      cvMeanError: meanEuclid,
      lambdaX: bestLambdaX,
      lambdaY: bestLambdaY,
      metadata: Map<String, dynamic>.from(metadata),
    );

    final report = CalibrationReport(
      isAcceptable: isAcceptable,
      meanNormalizedError: meanEuclid,
      horizontalError: meanErrX,
      verticalError: meanErrY,
      validSamplesUsed: allSamples.length,
      selectedLambdaX: bestLambdaX,
      selectedLambdaY: bestLambdaY,
      warningMessage: warning,
    );

    return (profile, report);
  }

  static List<_CalibrationSample> _filterTargetOutliersMad(
    List<_CalibrationSample> samples, {
    double madMultiplier = 2.5,
  }) {
    if (samples.length <= 3) return List<_CalibrationSample>.from(samples);

    final medH = computeMedian(samples.map((s) => s.features[0]).toList());
    final medV = computeMedian(samples.map((s) => s.features[1]).toList());

    final dists = samples.map((s) {
      final dh = s.features[0] - medH;
      final dv = s.features[1] - medV;
      return math.sqrt(dh * dh + dv * dv);
    }).toList(growable: false);

    final medDist = computeMedian(dists);
    final absDevs = dists.map((d) => (d - medDist).abs()).toList(growable: false);
    final mad = computeMedian(absDevs);

    if (mad < 1e-6) {
      return List<_CalibrationSample>.from(samples);
    }

    final threshold = medDist + madMultiplier * (1.4826 * mad);
    final kept = <_CalibrationSample>[];
    for (var i = 0; i < samples.length; i++) {
      if (dists[i] <= threshold) {
        kept.add(samples[i]);
      }
    }

    if (kept.length < 3) {
      final indices = List<int>.generate(samples.length, (i) => i)
        ..sort((a, b) => dists[a].compareTo(dists[b]));
      return indices.take(3).map((i) => samples[i]).toList(growable: false);
    }
    return kept;
  }

  static (List<double>, List<double>) _computeStandardizer(List<List<double>> x) {
    final n = x.length;
    final d = x.first.length;
    final mean = List<double>.filled(d, 0.0);
    final std = List<double>.filled(d, 0.0);

    for (var j = 0; j < d; j++) {
      var sum = 0.0;
      for (var i = 0; i < n; i++) {
        sum += x[i][j];
      }
      mean[j] = sum / n;
    }

    for (var j = 0; j < d; j++) {
      var sqSum = 0.0;
      for (var i = 0; i < n; i++) {
        final diff = x[i][j] - mean[j];
        sqSum += diff * diff;
      }
      final s = math.sqrt(sqSum / n);
      std[j] = math.max(s, kFeatureMinStd[j]);
    }

    return (mean, std);
  }

  static List<List<double>> _standardize(
    List<List<double>> x,
    List<double> mean,
    List<double> std,
  ) {
    final d = mean.length;
    return List<List<double>>.generate(x.length, (i) {
      return List<double>.generate(d, (j) => (x[i][j] - mean[j]) / std[j]);
    });
  }

  static List<double> _solveWeightedRidgeUnpenalizedIntercept(
    List<List<double>> xStd,
    List<double> y,
    double regLambda,
    List<double> penaltyMultipliers,
  ) {
    final n = xStd.length;
    final d = xStd.first.length;
    final p = d + 1;

    final a = List<List<double>>.generate(p, (_) => List<double>.filled(p, 0.0));
    final b = List<double>.filled(p, 0.0);

    for (var i = 0; i < n; i++) {
      final row = xStd[i];
      final yi = y[i];

      a[0][0] += 1.0;
      b[0] += yi;
      for (var j = 0; j < d; j++) {
        final v = row[j];
        a[0][j + 1] += v;
        a[j + 1][0] += v;
        b[j + 1] += v * yi;
      }
      for (var j = 0; j < d; j++) {
        final vj = row[j];
        for (var k = j; k < d; k++) {
          final prod = vj * row[k];
          a[j + 1][k + 1] += prod;
          if (k != j) {
            a[k + 1][j + 1] += prod;
          }
        }
      }
    }

    a[0][0] += 1e-9;
    for (var j = 0; j < d; j++) {
      a[j + 1][j + 1] += regLambda * penaltyMultipliers[j];
    }

    return solveLinearSystem(a, b);
  }

  (double, List<double>) _selectLambdaLogoCv(
    List<List<double>> xAll,
    List<double> yAll,
    List<int> groupIds,
    List<int> uniqueGroups,
    List<double> penaltyMultipliers,
  ) {
    var bestLambda = lambdaGrid.first;
    var bestMse = double.infinity;
    var bestPreds = List<double>.filled(yAll.length, 0.0);

    for (final lam in lambdaGrid) {
      final oofPreds = List<double>.filled(yAll.length, 0.0);

      for (final gid in uniqueGroups) {
        final xTrain = <List<double>>[];
        final yTrain = <double>[];
        final valIndices = <int>[];

        for (var i = 0; i < groupIds.length; i++) {
          if (groupIds[i] == gid) {
            valIndices.add(i);
          } else {
            xTrain.add(xAll[i]);
            yTrain.add(yAll[i]);
          }
        }

        final (mean, std) = _computeStandardizer(xTrain);
        final xTrainStd = _standardize(xTrain, mean, std);
        final weights = _solveWeightedRidgeUnpenalizedIntercept(
          xTrainStd,
          yTrain,
          lam,
          penaltyMultipliers,
        );

        for (final idx in valIndices) {
          var pred = weights[0];
          final row = xAll[idx];
          for (var j = 0; j < kGazeFeatureDim; j++) {
            pred += weights[j + 1] * ((row[j] - mean[j]) / std[j]);
          }
          oofPreds[idx] = pred;
        }
      }

      var sqErr = 0.0;
      for (var i = 0; i < yAll.length; i++) {
        final diff = oofPreds[i] - yAll[i];
        sqErr += diff * diff;
      }
      final mse = sqErr / yAll.length;

      if (mse < bestMse) {
        bestMse = mse;
        bestLambda = lam;
        bestPreds = oofPreds;
      }
    }

    return (bestLambda, bestPreds);
  }
}
