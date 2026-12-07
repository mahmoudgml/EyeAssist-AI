import 'package:eye_assist_gaze/eye_assist_gaze.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('GazePoint JSON contract', () {
    test('serializes exact required keys and types', () {
      const point = GazePoint(
        x: 0.65,
        y: 0.32,
        confidence: 0.91,
        timestamp: 1765000000,
      );
      final json = point.toJson();
      expect(json.keys.toSet(), <String>{'x', 'y', 'confidence', 'timestamp'});
      expect(json['x'], closeTo(0.65, 1e-6));
      expect(json['y'], closeTo(0.32, 1e-6));
      expect(json['confidence'], closeTo(0.91, 1e-6));
      expect(json['timestamp'], 1765000000);
    });
  });

  group('OneEuroFilter2D', () {
    test('returns first point unchanged and resets cleanly', () {
      final filter = OneEuroFilter2D();
      final (x1, y1) = filter.filter(0.25, 0.75, 1000);
      expect(x1, closeTo(0.25, 1e-9));
      expect(y1, closeTo(0.75, 1e-9));

      filter.reset();
      final (x2, y2) = filter.filter(0.9, 0.1, 1033);
      expect(x2, closeTo(0.9, 1e-9));
      expect(y2, closeTo(0.1, 1e-9));
    });
  });

  group('MockEyeGazeTracker', () {
    test('streams normalized coordinates and calibrates', () async {
      final tracker = MockEyeGazeTracker();
      await tracker.initialize(const GazeTrackerConfig(targetFps: 30));
      await tracker.start();
      tracker.setSimulatedTarget(0.7, 0.3);

      final first = await tracker.gazeStream.first;
      expect(first.x, inInclusiveRange(0.0, 1.0));
      expect(first.y, inInclusiveRange(0.0, 1.0));
      expect(first.state, TrackingState.uncalibrated);

      await tracker.beginCalibration();
      final ok = await tracker.captureCalibrationPoint(
        targetX: 0.5,
        targetY: 0.5,
        settleDuration: const Duration(milliseconds: 10),
        captureDuration: const Duration(milliseconds: 10),
      );
      expect(ok, isTrue);
      final report = await tracker.completeCalibration();
      expect(report.isAcceptable, isTrue);
      expect(tracker.isCalibrated, isTrue);

      await tracker.dispose();
    });
  });

  group('EvaluationMetrics', () {
    test('computes mean, median, P95, jitter, and leaves radial hit-rate null by default', () {
      const obs = <TargetObservation>[
        TargetObservation(
          targetX: 0.2,
          targetY: 0.2,
          predictedX: 0.23,
          predictedY: 0.24,
          sampleCount: 20,
          jitterStdNorm: 0.015,
          jitterStdPx: 15.0,
        ),
        TargetObservation(
          targetX: 0.5,
          targetY: 0.5,
          predictedX: 0.50,
          predictedY: 0.50,
          sampleCount: 20,
          jitterStdNorm: 0.020,
          jitterStdPx: 20.0,
        ),
        TargetObservation(
          targetX: 0.8,
          targetY: 0.8,
          predictedX: 0.70,
          predictedY: 0.80,
          sampleCount: 20,
          jitterStdNorm: 0.025,
          jitterStdPx: 25.0,
        ),
      ];
      final summary = computeEvaluationSummary(
        observations: obs,
        screenWidthPx: 1000,
        screenHeightPx: 1000,
        meanFps: 29.5,
      );
      expect(summary.meanNormError, closeTo(0.05, 1e-6));
      expect(summary.medianNormError, closeTo(0.05, 1e-6));
      expect(summary.p95NormError, closeTo(0.095, 1e-6));
      expect(summary.meanPixelError, closeTo(50.0, 1e-4));
      expect(summary.medianPixelError, closeTo(50.0, 1e-4));
      expect(summary.p95PixelError, closeTo(95.0, 1e-4));
      expect(summary.meanFixationJitterNorm, closeTo(0.020, 1e-6));
      expect(summary.meanFixationJitterPx, closeTo(20.0, 1e-4));
      expect(summary.diagnosticHitRadiusNorm, isNull);
      expect(summary.diagnosticTargetHitRate, isNull);
    });

    test('computes configurable diagnostic radial point proximity when requested', () {
      const obs = <TargetObservation>[
        TargetObservation(
          targetX: 0.2,
          targetY: 0.2,
          predictedX: 0.23,
          predictedY: 0.24,
          sampleCount: 20,
        ), // norm error = 0.05
        TargetObservation(
          targetX: 0.5,
          targetY: 0.5,
          predictedX: 0.50,
          predictedY: 0.50,
          sampleCount: 20,
        ), // norm error = 0.00
        TargetObservation(
          targetX: 0.8,
          targetY: 0.8,
          predictedX: 0.65,
          predictedY: 0.80,
          sampleCount: 20,
        ), // norm error = 0.15
      ];
      final strict = computeEvaluationSummary(
        observations: obs,
        screenWidthPx: 1000,
        screenHeightPx: 1000,
        diagnosticHitRadiusNorm: 0.08,
      );
      expect(strict.diagnosticTargetHitCount, 2);
      expect(strict.diagnosticTargetMissCount, 1);
      expect(strict.diagnosticTargetHitRate, closeTo(2.0 / 3.0, 1e-6));

      final wide = computeEvaluationSummary(
        observations: obs,
        screenWidthPx: 1000,
        screenHeightPx: 1000,
        diagnosticHitRadiusNorm: 0.16,
      );
      expect(wide.diagnosticTargetHitCount, 3);
      expect(wide.diagnosticTargetMissCount, 0);
      expect(wide.diagnosticTargetHitRate, closeTo(1.0, 1e-6));
    });
  });

  group('CalibrationProfile v3 versioning & safety', () {
    test('rejects incompatible v1 and v2 calibration profiles with FormatException', () {
      const legacyV1Json =
          '{"version":1,"featureMean":[0.0],"featureStd":[1.0],"weightsX":[0.5,0.1],"weightsY":[0.5,0.1]}';
      const legacyV2Json =
          '{"version":2,"featureMean":[0.0],"featureStd":[1.0],"weightsX":[0.5,0.1],"weightsY":[0.5,0.1]}';
      expect(
        () => CalibrationProfile.fromJson(legacyV1Json),
        throwsA(isA<FormatException>()),
      );
      expect(
        () => CalibrationProfile.fromJson(legacyV2Json),
        throwsA(isA<FormatException>()),
      );
    });

    test('TrackingState.isSafeForSelection blocks selection during postureDrift and blinking', () {
      expect(TrackingState.tracking.isSafeForSelection, isTrue);
      expect(TrackingState.postureDrift.isSafeForSelection, isFalse);
      expect(TrackingState.blinking.isSafeForSelection, isFalse);
      expect(TrackingState.noFaceDetected.isSafeForSelection, isFalse);
    });

    test('GazeTrackerConfig defaults include blink onset, hysteresis, and recovery settings', () {
      const cfg = GazeTrackerConfig();
      expect(cfg.smoothingMinCutoff, closeTo(0.45, 1e-9));
      expect(cfg.smoothingBeta, closeTo(0.35, 1e-9));
      expect(cfg.blinkThreshold, closeTo(0.42, 1e-9));
      expect(cfg.blinkExitThreshold, lessThan(cfg.blinkThreshold));
      expect(cfg.blinkRecoveryFrames, 2);
      expect(cfg.blinkRecoveryMinMs, 15);
    });
  });
}
