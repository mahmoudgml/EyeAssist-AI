# Flutter Team Next Steps — Practical Integration & Validation Runbook

This ordered runbook gives the Flutter developer everything needed to verify, integrate, and device-test the **Phase 1 `eye_assist_gaze` plugin (Schema v3)** inside EyeAssist Patient Mode.

> **Reference Docs:** For full API signatures see [gaze_tracking/FLUTTER_INTEGRATION.md](gaze_tracking/FLUTTER_INTEGRATION.md); for exact state rules see [gaze_tracking/FAILURE_HANDLING_AND_TRACKING_STATES.md](gaze_tracking/FAILURE_HANDLING_AND_TRACKING_STATES.md); for current test status see [gaze_tracking/VALIDATION_STATUS.md](gaze_tracking/VALIDATION_STATUS.md).

---

## Step 1 — Run Dart Analysis & Python ↔ Dart Golden Parity Tests First

Because the Flutter SDK was not available on the AI development machine, these checks are currently **BLOCKED** and must be verified first on your workstation:

```bash
cd flutter_plugin/eye_assist_gaze
flutter pub get
flutter analyze
flutter test
```

**Expected outcome:**
- `flutter analyze`: **0 errors / 0 warnings** (fix any SDK-version lint differences if needed without altering v3 engine math).
- `flutter test`: Both `test/gaze_engine_test.dart` and **`test/golden_parity_test.dart`** pass—proving numerical parity (`1e-6` features/CV, `1e-5` weights & inference outputs) against `shared/golden_test_vectors.json` (`schemaVersion: 3`).

---

## Step 2 — Start Patient Mode Integration With `MockEyeGazeTracker`

Do **not** wait for mobile camera setup to build the virtual keyboard UI. Add the plugin as a local path dependency in the Patient Mode app's `pubspec.yaml`:

```yaml
dependencies:
  eye_assist_gaze:
    path: ../flutter_plugin/eye_assist_gaze
  permission_handler: ^11.3.1
  shared_preferences: ^2.3.0   # or your preferred local storage package
```

Import **only** the 7 public API symbols (`show EyeGazeTracker, MediaPipeEyeGazeTracker, MockEyeGazeTracker, GazeTrackerConfig, GazePoint, TrackingState, CalibrationReport`), instantiate `MockEyeGazeTracker()`, and steer the simulated cursor with pointer/mouse drag (`setSimulatedTarget(nx, ny)`) on an emulator or desktop build.

---

## Step 3 — Integrate Patient Mode Virtual Keyboard & Dwell Selection

1. **Map normalized coordinates to your keyboard viewport:**
   ```dart
   final double logicalX = gaze.x * viewportWidth;
   final double logicalY = gaze.y * viewportHeight;
   ```
2. **Design for RGB vertical precision:** Because desktop webcam validation showed vertical error (`~8.1–8.7%`) is roughly twice horizontal error (`~3.2–4.4%`), start with **spacious key grids** (e.g., `4×3`, `5×3`, or `5×4` tiles with generous row height) rather than dense 10-column QWERTY rows.
3. **Enforce the mandatory dwell selection guard:**
   ```dart
   final bool canAdvanceDwell =
       gaze.state.isSafeForSelection && gaze.confidence >= 0.60;
   ```
4. **Subscribe to `stateStream` BEFORE calling `initialize()`** (broadcast streams do not replay prior states).

---

## Step 4 — Test Calibration Success, Failure & Profile Persistence

Build the calibration screen using the **interleaved 9-point grid** (`(0.50, 0.50)`, `(0.10, 0.12)`, `(0.90, 0.88)`, `(0.90, 0.12)`, `(0.10, 0.88)`, `(0.50, 0.12)`, `(0.50, 0.88)`, `(0.10, 0.50)`, `(0.90, 0.50)`), ensuring `tracker.start()` has already been called:

- [ ] **Check every point result:** Check the `bool` returned by `captureCalibrationPoint(...)`. If `false` (`< minValidFrames`), show a brief prompt and retry that target dot.
- [ ] **Check `CalibrationReport.isAcceptable`:** If `false` (`meanNormalizedError > 0.14`), display `report.warningMessage` and offer immediate recalibration instead of entering Patient Mode blindly.
- [ ] **Handle insufficient targets (`StateError`):** Catch `StateError` from `completeCalibration()` if fewer than 4 distinct targets captured valid frames.
- [ ] **Persist & validate profiles:** Save `tracker.exportCalibrationProfile()` locally; on app restart, wrap `await tracker.importCalibrationProfile(savedJson)` in `try { ... } on FormatException` so incompatible v1/v2 or corrupted profiles cleanly prompt recalibration.

---

## Step 5 — Verify Safe Selection Behavior for Every `TrackingState`

Confirm in UI/widget tests (and later on hardware) that **no accidental key press** occurs across all non-tracking states:

- [ ] `TrackingState.tracking` (`confidence >= 0.60`): Advances dwell timer on focused key.
- [ ] `TrackingState.tracking` (`confidence < 0.60`): Does **not** advance dwell timer.
- [ ] `TrackingState.blinking` (`confidence == 0.25`): **Pauses/holds** active dwell timer without resetting or firing selection.
- [ ] `TrackingState.blinking` (`confidence == 0.05`, prolonged `> 350 ms`): Cancels/resets dwell timer.
- [ ] `TrackingState.postureDrift` (`confidence <= 0.25`): **Blocks selection**, cancels dwell, and displays `tracker.lastDriftReason` with a caregiver "Recalibrate" action; clears automatically when state returns to `tracking`.
- [ ] `TrackingState.noFaceDetected` & `TrackingState.lowLightOrOccluded`: Cancels/pauses dwell and shows a subtle status indicator.
- [ ] `TrackingState.uncalibrated`, `uninitialized`, `error`: Disables keyboard typing and guides user to calibration or camera recovery.
- [ ] **App lifecycle:** Wire `WidgetsBindingObserver.didChangeAppLifecycleState` → `pause()` on `paused`/`inactive`, `resume()` on `resumed`, and `dispose()` on widget teardown.

---

## Step 6 — Switch to `MediaPipeEyeGazeTracker` & Configure Android / iOS

### Android Host-App Setup
1. Copy `models/face_landmarker.task` from the repo to **`android/app/src/main/assets/face_landmarker.task`** (native Android `assets/`, **not** Flutter's `pubspec.yaml` `assets:` folder). Keep default `modelAssetPath: 'face_landmarker.task'`.
2. In `android/app/build.gradle`: confirm `minSdkVersion >= 24`, `compileSdk >= 34`, Java 17 / Kotlin `1.9.24`-compatible Gradle toolchain.
3. Confirm `MainActivity` extends `FlutterActivity` or `FlutterFragmentActivity` (implements `androidx.lifecycle.LifecycleOwner`).
4. Request runtime `Permission.camera.request()` in Flutter **before** calling `tracker.start()`.

### iOS Host-App Setup (macOS + Xcode)
1. Add `models/face_landmarker.task` directly to Xcode's **`Runner` target resources (bundle root)** with **"Copy items if needed"** and **`Runner` Target Membership** checked. Keep bare default `modelAssetPath: 'face_landmarker.task'`.
2. Add `NSCameraUsageDescription` to `ios/Runner/Info.plist`.
3. Set `platform :ios, '13.0'` in `ios/Podfile` and run `cd ios && pod install` (verify `MediaPipeTasksVision` pod resolves cleanly with Swift `5.9`).
4. Lock Patient Mode screen orientation via `SystemChrome.setPreferredOrientations(...)` (required so calibration stays valid and because iOS `AVCaptureConnection.videoOrientation` is captured when `start()` creates the session).
5. Request runtime camera permission before calling `tracker.start()`.

---

## Step 7 — Run Standalone Harness & Physical-Device Validation

*(Optional quick check with the included example app before full Patient Mode testing:)*
```bash
cd flutter_plugin/eye_assist_gaze/example
flutter create --platforms=android,ios .
# Copy face_landmarker.task into example/android/app/src/main/assets/ and example/ios/Runner/
# Add NSCameraUsageDescription to example/ios/Runner/Info.plist and minSdkVersion 24 on Android
flutter run
```

Execute on **both a physical Android device and a physical iOS device** (recording results in [testing_and_evaluation_protocol.md](testing_and_evaluation_protocol.md)):
1. **Verify axis polarity & mirroring first:** Looking left → `x → 0.0`, right → `x → 1.0`, up → `y → 0.0`, down → `y → 1.0`.
2. **Verify natural behaviors without recalibration:** Blinking (confirm zero downward cursor jump), speaking aloud (confirm no vertical shift or false `posture_drift`), covering/uncovering camera (confirm 3-frame re-entry recovery), leaning away and returning (confirm `posture_drift` warning & auto-recovery), and backgrounding/resuming app.
3. **Run isolated Diagnostic Mode (12-point clean eval):** Toggle **Diagnostic Mode** in `example/lib/main.dart` (`900 ms` settle, hidden cursor) to record mobile unseen-target error, fixation jitter, and FPS.
4. **Test real Patient Mode virtual-keyboard dwell accuracy:** Measure actual key selection hit-rate, false-selection rate, and typing speed on physical hardware, plus a 10-minute thermal/FPS endurance check.
5. **Do not tune v3 engine defaults prematurely:** Only adjust `GazeTrackerConfig` parameters (`smoothingMinCutoff`, `smoothingBeta`, `blinkThreshold`, `targetFps`, `useGpuDelegate`) if physical-device measurements show a specific need.
