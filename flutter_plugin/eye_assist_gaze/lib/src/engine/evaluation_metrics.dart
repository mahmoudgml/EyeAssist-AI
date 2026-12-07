import 'dart:math' as math;

/// Single unseen-target accuracy and stationary-jitter observation used strictly
/// by offline tests and optional developer diagnostic harnesses.
///
/// Isolated from the production [GazeEngine] pipeline.
class TargetObservation {
  const TargetObservation({
    required this.targetX,
    required this.targetY,
    required this.predictedX,
    required this.predictedY,
    required this.sampleCount,
    this.jitterStdNorm,
    this.jitterStdPx,
  });

  final double targetX;
  final double targetY;
  final double predictedX;
  final double predictedY;
  final int sampleCount;
  final double? jitterStdNorm;
  final double? jitterStdPx;
}

/// Comprehensive unseen-target diagnostic summary (normalized + pixel error,
/// fixation stability, FPS, and optional radial point-target proximity hit-rate).
///
/// Important: [diagnosticTargetHitRate] (when [diagnosticHitRadiusNorm] is
/// explicitly supplied by a diagnostic caller) measures geometric proximity to
/// point targets only. It does NOT measure virtual keyboard selection accuracy,
/// which depends on rectangular key hit-boxes, inter-key spacing, and temporal
/// dwell-time selection behavior.
class EvaluationSummary {
  const EvaluationSummary({
    required this.targetsEvaluated,
    required this.screenWidthPx,
    required this.screenHeightPx,
    required this.meanNormError,
    required this.medianNormError,
    required this.p95NormError,
    required this.meanNormErrorX,
    required this.meanNormErrorY,
    required this.meanPixelError,
    required this.medianPixelError,
    required this.p95PixelError,
    this.meanFixationJitterNorm,
    this.meanFixationJitterPx,
    this.diagnosticHitRadiusNorm,
    this.diagnosticTargetHitCount,
    this.diagnosticTargetMissCount,
    this.diagnosticTargetHitRate,
    this.meanFps,
  });

  final int targetsEvaluated;
  final double screenWidthPx;
  final double screenHeightPx;
  final double meanNormError;
  final double medianNormError;
  final double p95NormError;
  final double meanNormErrorX;
  final double meanNormErrorY;
  final double meanPixelError;
  final double medianPixelError;
  final double p95PixelError;
  final double? meanFixationJitterNorm;
  final double? meanFixationJitterPx;

  /// Optional caller-configured radial tolerance in normalized screen space.
  /// Null unless explicitly requested by a diagnostic experiment.
  final double? diagnosticHitRadiusNorm;
  final int? diagnosticTargetHitCount;
  final int? diagnosticTargetMissCount;
  final double? diagnosticTargetHitRate;

  final double? meanFps;

  Map<String, dynamic> toJson() => <String, dynamic>{
        'targetsEvaluated': targetsEvaluated,
        'screenResolutionPx': <String, double>{
          'width': screenWidthPx,
          'height': screenHeightPx,
        },
        'normalizedError': <String, double>{
          'mean': double.parse(meanNormError.toStringAsFixed(6)),
          'median': double.parse(medianNormError.toStringAsFixed(6)),
          'p95': double.parse(p95NormError.toStringAsFixed(6)),
          'meanX': double.parse(meanNormErrorX.toStringAsFixed(6)),
          'meanY': double.parse(meanNormErrorY.toStringAsFixed(6)),
        },
        'pixelError': <String, double>{
          'mean': double.parse(meanPixelError.toStringAsFixed(2)),
          'median': double.parse(medianPixelError.toStringAsFixed(2)),
          'p95': double.parse(p95PixelError.toStringAsFixed(2)),
        },
        'fixationStability': <String, double?>{
          'meanJitterNorm': meanFixationJitterNorm != null
              ? double.parse(meanFixationJitterNorm!.toStringAsFixed(6))
              : null,
          'meanJitterPx': meanFixationJitterPx != null
              ? double.parse(meanFixationJitterPx!.toStringAsFixed(2))
              : null,
        },
        if (diagnosticHitRadiusNorm != null)
          'diagnosticPointHitProximity': <String, dynamic>{
            'note':
                'Geometric point-target proximity only; not virtual keyboard dwell selection accuracy.',
            'hitRadiusNorm':
                double.parse(diagnosticHitRadiusNorm!.toStringAsFixed(4)),
            'hits': diagnosticTargetHitCount,
            'misses': diagnosticTargetMissCount,
            'hitRate': diagnosticTargetHitRate != null
                ? double.parse(diagnosticTargetHitRate!.toStringAsFixed(4))
                : null,
          },
        'meanFps':
            meanFps != null ? double.parse(meanFps!.toStringAsFixed(2)) : null,
      };
}

/// Linear-interpolated percentile matching NumPy & Python `evaluation.percentile`.
double computePercentile(List<double> values, double pct) {
  if (values.isEmpty) return 0.0;
  final ordered = List<double>.from(values)..sort();
  if (ordered.length == 1) return ordered.first;
  final rank = (pct / 100.0) * (ordered.length - 1);
  final lo = rank.floor();
  final hi = rank.ceil();
  final frac = rank - lo;
  return ordered[lo] * (1.0 - frac) + ordered[hi] * frac;
}

/// Compute mean, median, and 95th percentile errors in normalized and pixel space,
/// plus fixation jitter and optional radial point-target proximity hit-rate.
///
/// [diagnosticHitRadiusNorm] is intentionally optional (default `null`) because no
/// single radial threshold is universally appropriate across screen sizes or keyboard
/// layouts.
EvaluationSummary computeEvaluationSummary({
  required List<TargetObservation> observations,
  required double screenWidthPx,
  required double screenHeightPx,
  double? meanFps,
  double? diagnosticHitRadiusNorm,
}) {
  if (observations.isEmpty) {
    throw ArgumentError('At least one TargetObservation is required.');
  }
  if (diagnosticHitRadiusNorm != null && diagnosticHitRadiusNorm <= 0.0) {
    throw ArgumentError('diagnosticHitRadiusNorm must be positive when provided.');
  }

  final normEuc = <double>[];
  final normX = <double>[];
  final normY = <double>[];
  final pixEuc = <double>[];
  final jitNorms = <double>[];
  final jitPxs = <double>[];

  for (final obs in observations) {
    final dx = (obs.predictedX - obs.targetX).abs();
    final dy = (obs.predictedY - obs.targetY).abs();
    normX.add(dx);
    normY.add(dy);
    normEuc.add(math.sqrt(dx * dx + dy * dy));
    final px = dx * screenWidthPx;
    final py = dy * screenHeightPx;
    pixEuc.add(math.sqrt(px * px + py * py));
    if (obs.jitterStdNorm != null) {
      jitNorms.add(obs.jitterStdNorm!);
    }
    if (obs.jitterStdPx != null) {
      jitPxs.add(obs.jitterStdPx!);
    }
  }

  final n = observations.length;
  final meanJitNorm = jitNorms.isNotEmpty
      ? jitNorms.reduce((a, b) => a + b) / jitNorms.length
      : null;
  final meanJitPx =
      jitPxs.isNotEmpty ? jitPxs.reduce((a, b) => a + b) / jitPxs.length : null;

  int? hits;
  int? misses;
  double? hitRate;
  if (diagnosticHitRadiusNorm != null) {
    hits = normEuc.where((err) => err <= diagnosticHitRadiusNorm).length;
    misses = n - hits;
    hitRate = hits / n;
  }

  return EvaluationSummary(
    targetsEvaluated: n,
    screenWidthPx: screenWidthPx,
    screenHeightPx: screenHeightPx,
    meanNormError: normEuc.reduce((a, b) => a + b) / n,
    medianNormError: computePercentile(normEuc, 50.0),
    p95NormError: computePercentile(normEuc, 95.0),
    meanNormErrorX: normX.reduce((a, b) => a + b) / n,
    meanNormErrorY: normY.reduce((a, b) => a + b) / n,
    meanPixelError: pixEuc.reduce((a, b) => a + b) / n,
    medianPixelError: computePercentile(pixEuc, 50.0),
    p95PixelError: computePercentile(pixEuc, 95.0),
    meanFixationJitterNorm: meanJitNorm,
    meanFixationJitterPx: meanJitPx,
    diagnosticHitRadiusNorm: diagnosticHitRadiusNorm,
    diagnosticTargetHitCount: hits,
    diagnosticTargetMissCount: misses,
    diagnosticTargetHitRate: hitRate,
    meanFps: meanFps,
  );
}
