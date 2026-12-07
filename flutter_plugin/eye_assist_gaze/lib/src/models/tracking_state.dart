/// Operational state of the EyeAssist gaze tracker.
enum TrackingState {
  uninitialized('uninitialized'),
  uncalibrated('uncalibrated'),
  tracking('tracking'),
  blinking('blinking'),
  postureDrift('posture_drift'),
  noFaceDetected('no_face_detected'),
  lowLightOrOccluded('low_light_or_occluded'),
  error('error');

  const TrackingState(this.wireValue);

  final String wireValue;

  /// True only when gaze coordinates are reliable enough for keyboard dwell selection.
  bool get isSafeForSelection => this == TrackingState.tracking;

  static TrackingState fromWireValue(String value) {
    for (final state in TrackingState.values) {
      if (state.wireValue == value) {
        return state;
      }
    }
    return TrackingState.error;
  }
}
