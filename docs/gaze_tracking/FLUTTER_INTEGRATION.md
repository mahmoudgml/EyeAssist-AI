# Flutter Integration Contract (`eye_assist_gaze`, Schema v3)

This document is the authoritative integration reference for connecting the `eye_assist_gaze` Flutter plugin to the EyeAssist Patient Mode application.

> [!NOTE]
> **Verification Status:** All Dart classes, signatures, platform channels, and native Kotlin/Swift setup requirements below have been **code-audited directly against source**. Actual `flutter analyze`, `flutter test`, Android Gradle builds, and iOS Xcode/CocoaPods builds remain **BLOCKED locally / PENDING** on the Flutter developer's workstation (see [VALIDATION_STATUS.md](VALIDATION_STATUS.md)).

---

## 1. Intended Public API vs. Internal Exports

Import only the 7 public Patient Mode symbols from `package:eye_assist_gaze/eye_assist_gaze.dart`:

```dart
import 'package:eye_assist_gaze/eye_assist_gaze.dart'
    show
        CalibrationReport,
        EyeGazeTracker,
        GazePoint,
        GazeTrackerConfig,
        MediaPipeEyeGazeTracker,
        MockEyeGazeTracker,
        TrackingState;
```

- **Do NOT depend on internal engine exports in Patient Mode:** `lib/eye_assist_gaze.dart` also exports internal engine classes (`GazeEngine`, `RidgeCalibrator`, `OneEuroFilter2D`, `RawFaceFeatures`, `CalibrationProfile`, `ExtractedFeatures`, `confidence_estimator`, and developer-only `evaluation_metrics.dart`) so unit and golden parity tests can access them. Patient Mode should depend **only** on the 7 symbols above.

---

## 2. Public Classes, Enums & Exact Method Signatures

### `abstract class EyeGazeTracker` ([eye_gaze_tracker.dart](../../flutter_plugin/eye_assist_gaze/lib/src/eye_gaze_tracker.dart))

```dart
abstract class EyeGazeTracker {
  Future<void> initialize([GazeTrackerConfig config = const GazeTrackerConfig()]);
  Future<void> start();
  Future<void> pause();
  Future<void> resume();
  Future<void> stop();
  Future<void> dispose();

  bool get isCalibrated;
  String? get lastDriftReason;
  Stream<GazePoint> get gazeStream;      // Broadcast stream (no replay)
  Stream<TrackingState> get stateStream; // Broadcast stream (deduplicated transitions)

  Future<void> beginCalibration();
  Future<bool> captureCalibrationPoint({
    required double targetX,
    required double targetY,
    Duration settleDuration = const Duration(milliseconds: 350),
    Duration captureDuration = const Duration(milliseconds: 1000),
    int minValidFrames = 8,
  });
  Future<CalibrationReport> completeCalibration({
    Map<String, dynamic> metadata = const <String, dynamic>{},
  });

  String? exportCalibrationProfile();
  Future<void> importCalibrationProfile(String profileJson);
}
```

### `MediaPipeEyeGazeTracker` vs. `MockEyeGazeTracker`

| Class | Backing Source | Intended Use | Extra Methods / Constructors |
| :--- | :--- | :--- | :--- |
| [MediaPipeEyeGazeTracker](../../flutter_plugin/eye_assist_gaze/lib/src/mediapipe_eye_gaze_tracker.dart) | Native Android Kotlin / iOS Swift MediaPipe (`com.eyeassist.gaze/methods`, `com.eyeassist.gaze/features`) + Dart v3 `GazeEngine` | Physical Android & iOS devices | `MediaPipeEyeGazeTracker({MethodChannel? methodChannel, EventChannel? eventChannel})` |
| [MockEyeGazeTracker](../../flutter_plugin/eye_assist_gaze/lib/src/mock_eye_gaze_tracker.dart) | Synthetic Dart `Timer.periodic` cursor (figure-8 sweep or pointer-steered) | Emulators, simulators, widget/UI keyboard development without a camera | `MockEyeGazeTracker({double simulatedNoise = 0.008})`, `setSimulatedTarget(double normalizedX, double normalizedY)`, `enableAutoSweep()` |

### `GazePoint` ([gaze_point.dart](../../flutter_plugin/eye_assist_gaze/lib/src/models/gaze_point.dart))
- `final double x` — Normalized horizontal position `[0.0, 1.0]` (`0.0` = left, `1.0` = right).
- `final double y` — Normalized vertical position `[0.0, 1.0]` (`0.0` = top, `1.0` = bottom).
- `final double confidence` — Reliability score `[0.0, 1.0]`.
- `final int timestamp` — Unix epoch milliseconds.
- `final TrackingState state` — Per-frame state (default `TrackingState.tracking`).
- `Map<String, dynamic> toJson()` — Emits exact 4-key contract `{"x", "y", "confidence", "timestamp"}`.
- `factory GazePoint.fromJson(Map<String, dynamic> json, {TrackingState state = TrackingState.tracking})`.

### `TrackingState` ([tracking_state.dart](../../flutter_plugin/eye_assist_gaze/lib/src/models/tracking_state.dart))
- Values: `uninitialized`, `uncalibrated`, `tracking`, `blinking`, `postureDrift`, `noFaceDetected`, `lowLightOrOccluded`, `error`.
- `final String wireValue` (`'posture_drift'`, `'no_face_detected'`, etc.).
- `bool get isSafeForSelection => this == TrackingState.tracking;`.
- `static TrackingState fromWireValue(String value)`.

### `CalibrationReport` ([calibration_report.dart](../../flutter_plugin/eye_assist_gaze/lib/src/models/calibration_report.dart))
- `final bool isAcceptable` (`meanNormalizedError <= 0.14`)
- `final double meanNormalizedError`, `horizontalError`, `verticalError`
- `final int validSamplesUsed`
- `final double selectedLambdaX`, `selectedLambdaY`
- `final String? warningMessage`

### `GazeTrackerConfig` Validated v3 Defaults ([gaze_tracker_config.dart](../../flutter_plugin/eye_assist_gaze/lib/src/models/gaze_tracker_config.dart))
- Native-forwarded (`toNativeMap()`): `targetFps = 30`, `useGpuDelegate = true`, `modelAssetPath = 'face_landmarker.task'`.
- Smoothing: `smoothingMinCutoff = 0.45`, `smoothingBeta = 0.35`, `smoothingDCutoff = 1.0`.
- Blink & recovery: `blinkThreshold = 0.42`, `blinkExitThreshold = 0.25`, `blinkOnsetDelta = 0.10`, `blinkOnsetMinLevel = 0.26`, `blinkAspectDropRatio = 0.58`, `blinkAspectExitRatio = 0.85`, `blinkRecoveryFrames = 2`, `blinkRecoveryMinMs = 15`, `blinkRecoveryMaxVDelta = 0.015`, `minEyeAspectRatio = 0.11`, `maxBlinkHoldMs = 350`.
- Re-entry & drift: `reentrySettleFrames = 3`, `postureDriftSustainMs = 1500`, `maxFacePositionDrift = 0.14`, `maxDistanceScaleDrift = 0.28`, `maxHeadPoseDriftRad = 0.35`, `minEyeWidth = 0.012`.

---

## 3. Host-App Setup: Permissions, Model Assets & Persistence

### A. Plugin Dependency (`pubspec.yaml`)
```yaml
dependencies:
  eye_assist_gaze:
    path: ../flutter_plugin/eye_assist_gaze
  permission_handler: ^11.3.1   # Host app owns runtime camera permission
  shared_preferences: ^2.3.0    # Optional: host app owns calibration JSON storage
```

### B. Android Setup
1. **Model file placement:** Copy [models/face_landmarker.task](../../models/face_landmarker.task) to host app's **`android/app/src/main/assets/face_landmarker.task`** (native Android `assets/`, **not** Flutter `pubspec.yaml` `assets:`). Keep default `modelAssetPath: 'face_landmarker.task'`.
2. **Gradle & Activity:** `minSdkVersion >= 24`, `compileSdk >= 34`, Java 17 / Kotlin `1.9.24`-compatible build, and `MainActivity` implementing `androidx.lifecycle.LifecycleOwner` (`FlutterActivity` / `FlutterFragmentActivity`).
3. **Permissions:** Plugin [AndroidManifest.xml](../../flutter_plugin/eye_assist_gaze/android/src/main/AndroidManifest.xml) already merges `android.permission.CAMERA`. Host app must request runtime camera permission **before** calling `tracker.start()`.

### C. iOS Setup
1. **Model file placement:** Add `face_landmarker.task` directly to Xcode's **`Runner` target resources (bundle root)** with **"Copy items if needed"** and **`Runner` Target Membership** checked. Keep bare default `modelAssetPath: 'face_landmarker.task'` (nested subdirectories fail `Bundle.main.path(forResource:ofType:)`).
2. **Info.plist & Podfile:** Add `NSCameraUsageDescription` to `ios/Runner/Info.plist`, set `platform :ios, '13.0'` in `ios/Podfile`, and run `cd ios && pod install`.
3. **Permissions:** Request runtime camera permission before `tracker.start()`.

### D. Local Calibration Profile Persistence
The plugin intentionally bundles **no storage dependency**. Store the `String?` returned by `exportCalibrationProfile()` in `shared_preferences` (or local file storage), and restore it via `await tracker.importCalibrationProfile(json)` inside a `try { ... } on FormatException` block so legacy/corrupted profiles cleanly fall back to recalibration.

---

## 4. Mandatory Dwell-Timer Behavior & Error Handling

```dart
final bool canAdvanceDwell =
    gaze.state.isSafeForSelection && gaze.confidence >= 0.60;
```

- **Advance dwell:** Only when `canAdvanceDwell == true` and `(gaze.x * width, gaze.y * height)` lies inside a key's rectangle.
- **Pause (hold) dwell:** During brief `TrackingState.blinking` (`confidence == 0.25`) so natural blinks never reset a patient's progress toward selecting a key.
- **Cancel/block dwell:** During `TrackingState.postureDrift` (display `tracker.lastDriftReason` + "Recalibrate" CTA), `noFaceDetected`, `lowLightOrOccluded`, prolonged blink (`confidence == 0.05`), or `uncalibrated`.
- **Error handling:** Wrap `initialize()` and `start()` in `try/catch` (`PlatformException`: `INIT_FAILED`, `NO_LIFECYCLE_OWNER`, `NOT_INITIALIZED`), listen to `stateStream` for `TrackingState.error`, and wrap `completeCalibration()` in `try/catch` (`StateError` if fewer than 4 valid targets were captured).
- **Lifecycle:** Wire `WidgetsBindingObserver.didChangeAppLifecycleState` to `tracker.pause()` on `paused`/`inactive`, `tracker.resume()` on `resumed`, and `tracker.dispose()` in `State.dispose()`.

---

## 5. Known Integration Risks & Mandatory Host-App Guards

1. **Always check `captureCalibrationPoint()`'s `bool` return value:** It returns `false` if fewer than `minValidFrames` (`8`) valid non-blink frames were collected during `captureDuration`. Offer an automatic or caregiver-triggered retry for that dot instead of silently continuing (note: `example/lib/main.dart` currently does not retry on `false`).
2. **Always check `CalibrationReport.isAcceptable` before entering Patient Mode:** Even if `completeCalibration()` succeeds (`>= 4` valid targets), if `report.isAcceptable == false` (`meanNormalizedError > 0.14`), display `report.warningMessage` and prompt recalibration rather than silently letting the patient type with poor calibration.
3. **Subscribe to `stateStream` BEFORE calling `initialize()`:** Both `gazeStream` and `stateStream` are broadcast streams with no replay, and there is no synchronous `currentState` getter.
4. **Call `start()` BEFORE `beginCalibration()` / `captureCalibrationPoint()`:** `captureCalibrationPoint()` passively buffers live frames arriving over `EventChannel`. Calling it while stopped or paused captures 0 frames and returns `false`.
5. **Lock screen orientation (especially on iOS):** [FaceLandmarkerController.swift](../../flutter_plugin/eye_assist_gaze/ios/Classes/FaceLandmarkerController.swift#L108-L115) reads `UIDevice.current.orientation` once when `start()` creates `AVCaptureSession`; mid-session rotation also invalidates spatial calibration. Lock Patient Mode to a fixed orientation (e.g., landscape or portrait) and prompt recalibration if orientation changes.
6. **iOS `useGpuDelegate` is currently a no-op:** Android honors `useGpuDelegate` with automatic CPU fallback, whereas [EyeAssistGazePlugin.swift](../../flutter_plugin/eye_assist_gaze/ios/Classes/EyeAssistGazePlugin.swift#L43-L63) relies on MediaPipe iOS's default delegate.
7. **Diagnostic Mode stays isolated:** Never invoke `evaluation_metrics.dart` or `diagnosticHitRadiusNorm` inside Patient Mode runtime tracking.
