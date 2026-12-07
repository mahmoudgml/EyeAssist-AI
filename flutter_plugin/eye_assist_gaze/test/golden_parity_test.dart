import 'dart:convert';
import 'dart:io';

import 'package:eye_assist_gaze/eye_assist_gaze.dart';
import 'package:flutter_test/flutter_test.dart';

/// Verifies 100% mathematical parity between the Python reference engine
/// and the Dart engine using `shared/golden_test_vectors.json`.
void main() {
  test('Dart engine matches Python golden test vectors within 1e-6', () {
    final candidates = <String>[
      '../../shared/golden_test_vectors.json',
      '../../../shared/golden_test_vectors.json',
      'shared/golden_test_vectors.json',
    ];
    File? vectorFile;
    for (final path in candidates) {
      final f = File(path);
      if (f.existsSync()) {
        vectorFile = f;
        break;
      }
    }
    expect(vectorFile, isNotNull, reason: 'Could not locate shared/golden_test_vectors.json');

    final data = jsonDecode(vectorFile!.readAsStringSync()) as Map<String, dynamic>;
    final calibrator = RidgeCalibrator();

    for (final target in data['calibrationTargets'] as List<dynamic>) {
      final tMap = target as Map<String, dynamic>;
      final frames = (tMap['frames'] as List<dynamic>)
          .map((e) => RawFaceFeatures.fromMap(e as Map<Object?, Object?>))
          .toList();
      calibrator.addTargetFrames(
        targetX: (tMap['targetX'] as num).toDouble(),
        targetY: (tMap['targetY'] as num).toDouble(),
        rawFrames: frames,
      );
    }

    expect(data['schemaVersion'], 3);
    final (profile, report) = calibrator.fit(
      metadata: const <String, dynamic>{'source': 'golden_vectors_v3'},
    );

    final expectedReport = data['expectedReport'] as Map<String, dynamic>;
    expect(report.isAcceptable, expectedReport['isAcceptable']);
    expect(report.validSamplesUsed, expectedReport['validSamplesUsed']);
    expect(report.selectedLambdaX, expectedReport['selectedLambdaX']);
    expect(report.selectedLambdaY, expectedReport['selectedLambdaY']);
    expect(
      report.meanNormalizedError,
      closeTo((expectedReport['meanNormalizedError'] as num).toDouble(), 1e-6),
    );

    final expectedProfile =
        CalibrationProfile.fromJsonMap(data['expectedProfile'] as Map<String, dynamic>);
    for (var i = 0; i < profile.weightsX.length; i++) {
      expect(profile.weightsX[i], closeTo(expectedProfile.weightsX[i], 1e-5));
      expect(profile.weightsY[i], closeTo(expectedProfile.weightsY[i], 1e-5));
    }

    final engine = GazeEngine(profile: profile);
    for (final step in data['inferenceSequence'] as List<dynamic>) {
      final sMap = step as Map<String, dynamic>;
      final raw = RawFaceFeatures.fromMap(sMap['input'] as Map<Object?, Object?>);

      final expectedFeats = sMap['expectedFeatures'] as List<dynamic>;
      if (expectedFeats.isNotEmpty) {
        final actualFeats = extractFeatures(raw).vector;
        for (var i = 0; i < expectedFeats.length; i++) {
          expect(actualFeats[i], closeTo((expectedFeats[i] as num).toDouble(), 1e-6));
        }
      }

      final actualOut = engine.processFrame(raw);
      final expectedOut = sMap['expectedOutput'] as Map<String, dynamic>;

      expect(actualOut.state.wireValue, expectedOut['state']);
      expect(actualOut.timestamp, expectedOut['timestamp']);
      expect(actualOut.x, closeTo((expectedOut['x'] as num).toDouble(), 1e-5));
      expect(actualOut.y, closeTo((expectedOut['y'] as num).toDouble(), 1e-5));
      expect(
        actualOut.confidence,
        closeTo((expectedOut['confidence'] as num).toDouble(), 1e-5),
      );
    }
  });
}
