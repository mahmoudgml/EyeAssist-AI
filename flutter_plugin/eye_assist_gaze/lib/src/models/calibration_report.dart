/// Quality metrics returned after fitting a user's calibration profile.
class CalibrationReport {
  const CalibrationReport({
    required this.isAcceptable,
    required this.meanNormalizedError,
    required this.horizontalError,
    required this.verticalError,
    required this.validSamplesUsed,
    required this.selectedLambdaX,
    required this.selectedLambdaY,
    this.warningMessage,
  });

  final bool isAcceptable;
  final double meanNormalizedError;
  final double horizontalError;
  final double verticalError;
  final int validSamplesUsed;
  final double selectedLambdaX;
  final double selectedLambdaY;
  final String? warningMessage;
}
