# `eye_assist_gaze` — Flutter Quick Setup & Integration Guide (Schema v3)

For the complete architecture, tracking-state rules, verified benchmarks, and limitations, read **[PHASE1_HANDOFF.md](PHASE1_HANDOFF.md)** and **[PHASE1_VALIDATION_STATUS.md](PHASE1_VALIDATION_STATUS.md)** first.

---

## 1. Add the Plugin Dependency

Add `eye_assist_gaze` as a local path dependency in the Flutter app's `pubspec.yaml`:

```yaml
dependencies:
  eye_assist_gaze:
    path: ../flutter_plugin/eye_assist_gaze
  permission_handler: ^11.3.1
```

---

## 2. Bundle the Local MediaPipe Model (`face_landmarker.task`)

All video processing is **100% local and offline**. Download the official Google MediaPipe Face Landmarker float16 model (~3.8 MB, Apache 2.0):

```text
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
```

Place it in both native app bundles:
- **Android:** `android/app/src/main/assets/face_landmarker.task`
- **iOS:** Add `face_landmarker.task` to Xcode under `Runner` (ensure **"Copy items if needed"** and the **Runner** target are checked).

---

## 3. Platform Configuration

### Android
1. `android/app/build.gradle`: `minSdkVersion 24`+, `compileSdk 34`+.
2. `android/app/src/main/AndroidManifest.xml`:
   ```xml
   <uses-permission android:name="android.permission.CAMERA" />
   ```
3. Ensure `MainActivity` implements `LifecycleOwner` (`FlutterFragmentActivity` / `FlutterActivity`).

### iOS
1. `ios/Podfile`: `platform :ios, '13.0'`.
2. `ios/Runner/Info.plist`:
   ```xml
   <key>NSCameraUsageDescription</key>
   <string>EyeAssist uses the front camera locally on your device to track eye gaze for hands-free communication. No video is stored or sent over the network.</string>
   ```
3. Run `cd ios && pod install`.

---

## 4. Verify Dart Analysis, Parity Tests & Example Harness

```bash
cd flutter_plugin/eye_assist_gaze
flutter pub get
flutter analyze
flutter test
```

To run the standalone developer harness (`example/`) on a physical phone:

```bash
cd flutter_plugin/eye_assist_gaze/example
flutter create --platforms=android,ios .
```
*(Copy `face_landmarker.task` and camera permission entries into `example/android/` and `example/ios/`, then run `flutter run`.)*

---

## 5. Production Usage With Validated v3 Defaults

```dart
final EyeGazeTracker tracker = useMockMode
    ? MockEyeGazeTracker()
    : MediaPipeEyeGazeTracker();

// Validated v3 defaults: smoothingMinCutoff=0.45, smoothingBeta=0.35,
// blinkThreshold=0.42, blinkRecoveryFrames=2, blinkRecoveryMinMs=15
await tracker.initialize(const GazeTrackerConfig(targetFps: 30));
await tracker.start();

tracker.gazeStream.listen((GazePoint gaze) {
  final payload = gaze.toJson(); // {"x", "y", "confidence", "timestamp"}

  // Mandatory guard before advancing virtual-keyboard dwell timers:
  if (gaze.state.isSafeForSelection && gaze.confidence >= 0.60) {
    final screenX = gaze.x * viewportWidth;
    final screenY = gaze.y * viewportHeight;
    // Highlight focused key & advance dwell timer
  } else if (gaze.state == TrackingState.blinking) {
    // Pause (hold, do not reset) active dwell timer during brief blinks
  } else if (gaze.state == TrackingState.postureDrift) {
    // Block selection & surface tracker.lastDriftReason
  }
});
```

Use the **interleaved 9-point grid** during calibration (`(0.50, 0.50)`, `(0.10, 0.12)`, `(0.90, 0.88)`, `(0.90, 0.12)`, `(0.10, 0.88)`, `(0.50, 0.12)`, `(0.50, 0.88)`, `(0.10, 0.50)`, `(0.90, 0.50)`) — see [PHASE1_HANDOFF.md](PHASE1_HANDOFF.md) Section B.3 for full calibration, profile persistence, and `pause()`/`resume()`/`dispose()` lifecycle examples.
