import 'dart:convert';

const int kCurrentProfileVersion = 3;
const int kExpectedFeatureDim = 6;

/// Serializable per-patient Ridge Regression calibration weights (schema v2).
class CalibrationProfile {
  const CalibrationProfile({
    required this.version,
    required this.featureMean,
    required this.featureStd,
    required this.weightsX,
    required this.weightsY,
    required this.neutralFaceCenterX,
    required this.neutralFaceCenterY,
    required this.neutralHeadYaw,
    required this.neutralHeadRoll,
    required this.neutralInterOcular,
    required this.cvMeanError,
    required this.lambdaX,
    required this.lambdaY,
    this.metadata = const <String, dynamic>{},
  });

  final int version;
  final List<double> featureMean;
  final List<double> featureStd;
  final List<double> weightsX;
  final List<double> weightsY;
  final double neutralFaceCenterX;
  final double neutralFaceCenterY;
  final double neutralHeadYaw;
  final double neutralHeadRoll;
  final double neutralInterOcular;
  final double cvMeanError;
  final double lambdaX;
  final double lambdaY;
  final Map<String, dynamic> metadata;

  Map<String, dynamic> toJsonMap() => <String, dynamic>{
        'version': version,
        'featureMean': featureMean,
        'featureStd': featureStd,
        'weightsX': weightsX,
        'weightsY': weightsY,
        'neutralFaceCenterX': neutralFaceCenterX,
        'neutralFaceCenterY': neutralFaceCenterY,
        'neutralHeadYaw': neutralHeadYaw,
        'neutralHeadRoll': neutralHeadRoll,
        'neutralInterOcular': neutralInterOcular,
        'cvMeanError': cvMeanError,
        'lambdaX': lambdaX,
        'lambdaY': lambdaY,
        'metadata': metadata,
      };

  String toJson() => jsonEncode(toJsonMap());

  factory CalibrationProfile.fromJsonMap(Map<String, dynamic> map) {
    final version = (map['version'] as num?)?.toInt() ?? -1;
    if (version != kCurrentProfileVersion) {
      throw FormatException(
        'Incompatible calibration profile version $version '
        '(expected version $kCurrentProfileVersion). Please recalibrate.',
      );
    }

    final featureMean = (map['featureMean'] as List<dynamic>)
        .map((e) => (e as num).toDouble())
        .toList(growable: false);
    final featureStd = (map['featureStd'] as List<dynamic>)
        .map((e) => (e as num).toDouble())
        .toList(growable: false);
    final weightsX = (map['weightsX'] as List<dynamic>)
        .map((e) => (e as num).toDouble())
        .toList(growable: false);
    final weightsY = (map['weightsY'] as List<dynamic>)
        .map((e) => (e as num).toDouble())
        .toList(growable: false);

    if (featureMean.length != kExpectedFeatureDim ||
        featureStd.length != kExpectedFeatureDim ||
        weightsX.length != kExpectedFeatureDim + 1 ||
        weightsY.length != kExpectedFeatureDim + 1) {
      throw const FormatException(
        'Corrupted calibration profile dimensions (expected $kExpectedFeatureDim features). '
        'Please recalibrate.',
      );
    }

    return CalibrationProfile(
      version: version,
      featureMean: featureMean,
      featureStd: featureStd,
      weightsX: weightsX,
      weightsY: weightsY,
      neutralFaceCenterX: (map['neutralFaceCenterX'] as num).toDouble(),
      neutralFaceCenterY: (map['neutralFaceCenterY'] as num).toDouble(),
      neutralHeadYaw: (map['neutralHeadYaw'] as num).toDouble(),
      neutralHeadRoll: (map['neutralHeadRoll'] as num).toDouble(),
      neutralInterOcular: (map['neutralInterOcular'] as num).toDouble(),
      cvMeanError: (map['cvMeanError'] as num).toDouble(),
      lambdaX: (map['lambdaX'] as num).toDouble(),
      lambdaY: (map['lambdaY'] as num).toDouble(),
      metadata: Map<String, dynamic>.from(
        map['metadata'] as Map<dynamic, dynamic>? ?? const <String, dynamic>{},
      ),
    );
  }

  factory CalibrationProfile.fromJson(String raw) =>
      CalibrationProfile.fromJsonMap(jsonDecode(raw) as Map<String, dynamic>);
}
