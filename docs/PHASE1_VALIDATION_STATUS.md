# EyeAssist — Phase 1 Validation & Verification Status

> [!WARNING]
> **Strict Honesty Policy:** Items marked **BLOCKED** or **PENDING DEVICE** have **not** been executed on a Flutter toolchain or physical mobile hardware and must not be represented as device-verified until completed on target hardware.

---

## 1. Component Validation Matrix

| Component | Implementation Status | Automated Test / Lint Status | Real-World / Hardware Status | Notes & Blockers |
| :--- | :---: | :---: | :---: | :--- |
| **Python Gaze Engine (v3)** (`python_prototype/eye_assist_gaze/`) | **Complete** | **PASSED** (`ruff check`: 0 errors; `pytest`: **36/36 passed** on Python 3.12.13) | **VERIFIED ON WINDOWS WEBCAM** (Runs #1–#5 + 4-blink trace replay) | Validated across calibration, talking, head tilt, posture drift, blink freeze/recovery, face loss, and back-to-back reproducibility (Runs #4 & #5). |
| **Shared Golden Parity Vectors** (`shared/golden_test_vectors.json`) | **Complete (`schemaVersion: 3`)** | **PASSED** (`test_golden_vectors.py`) | — | Locks deterministic calibration weights, feature vectors, multi-frame blink sequence, re-entry settle, and posture drift outputs. |
| **Dart Gaze Engine & Public API** (`flutter_plugin/eye_assist_gaze/lib/`) | **Complete (Source-mirrored to v3)** | **BLOCKED** (`flutter analyze` / `flutter test` not run — Flutter/Dart SDK unavailable on AI dev machine) | **PENDING DEVICE** | Mathematically mirrored line-for-line to Python v3 and wired to `test/golden_parity_test.dart` (`1e-5` tolerance). First step on Flutter machine: run `flutter test`. |
| **Flutter Diagnostic Example Harness** (`flutter_plugin/eye_assist_gaze/example/`) | **Complete (Dart source)** | **BLOCKED** (Flutter SDK unavailable) | **PENDING DEVICE** | Separates Normal Live Mode from optional Diagnostic Mode (`900 ms` settle, hidden cursor, jitter, configurable radial proximity). Requires `flutter create --platforms=android,ios .` once on Flutter machine. |
| **Android Native Bridge** (`android/.../*.kt`, `build.gradle`) | **Complete (Code-audited)** | **BLOCKED** (Android SDK / Gradle / Flutter SDK unavailable) | **PENDING ANDROID DEVICE** | Uses `com.google.mediapipe:tasks-vision:0.10.21` + CameraX `1.3.4` (`minSdk 24`). Column-major 4×4 matrix indexing, upright rotation/mirroring, GPU→CPU fallback, and executor-safe `dispose()` audited in source; **physical camera orientation/mirroring and FPS/thermals unverified**. |
| **iOS Native Bridge** (`ios/Classes/*.swift`, `.podspec`) | **Complete (Code-audited)** | **BLOCKED** (macOS / Xcode / CocoaPods unavailable on Windows) | **PENDING iOS DEVICE** | Uses `AVFoundation` + `MediaPipeTasksVision` (`iOS 13.0+`), monotonic `systemUptime` timestamps, explicit `(row, col)` matrix access, and orientation mapping. **Uncompiled in Xcode; CocoaPod version API compatibility and physical camera behavior unverified**. |
| **End-to-End Virtual Keyboard Selection** | **Out of Scope (Phase 1 AI)** | — | **NOT YET MEASURED** | Owned by Flutter Patient Mode UI; actual key hit-rate and dwell-selection error rates must be measured once the Flutter keyboard integrates `eye_assist_gaze`. |

---

## 2. Preserved Experimental Evidence Inventory (`reports/`)

All historical runs and diagnostic traces are preserved unmodified:

- **Run #1 (Baseline v1 — uncovered head-drift & row-order leak):**
  - [calibration_profile_run1.json](../reports/run1_baseline/calibration_profile_run1.json)
  - [webcam_eval_report_run1.json](../reports/run1_baseline/webcam_eval_report_run1.json)
- **Run #2 (Head-invariant v2 — eliminated jaw/posture blowup, added `posture_drift` & re-entry):**
  - [calibration_profile_run2.json](../reports/run2_improved/calibration_profile_run2.json)
  - [webcam_eval_report_run2.json](../reports/run2_improved/webcam_eval_report_run2.json)
  - [run1_vs_run2_comparison.md](../reports/run1_vs_run2_comparison.md)
- **Run #3 (Binocular v3 + velocity-adaptive One-Euro + 4-blink trace capture):**
  - [calibration_profile_run3.json](../reports/run3_jitter/calibration_profile_run3.json)
  - [webcam_eval_report_run3.json](../reports/run3_jitter/webcam_eval_report_run3.json)
  - [blink_trace.csv](../reports/run3_jitter/blink_trace.csv) *(156 real webcam frames across 4 blinks)*
- **Run #4 (Clean `900 ms` hidden-cursor evaluation on v3):**
  - [calibration_profile_run4.json](../reports/run4_clean_eval/calibration_profile_run4.json)
  - [webcam_eval_report_run4.json](../reports/run4_clean_eval/webcam_eval_report_run4.json)
  - [phase1_runs_1_to_4_summary.md](../reports/phase1_runs_1_to_4_summary.md)
- **Run #5 (Independent same-protocol reproducibility run on v3):**
  - [calibration_profile_run5.json](../reports/run5_reproducibility/calibration_profile_run5.json)
  - [webcam_eval_report_run5.json](../reports/run5_reproducibility/webcam_eval_report_run5.json)
  - [run4_vs_run5_reproducibility.md](../reports/run4_vs_run5_reproducibility.md)

---

## 3. Mandatory Verification Checklist for the Flutter Developer

Run these steps in order on a machine with Flutter SDK + Android Studio / Xcode installed:

### Step 1 — Automated Dart & Parity Verification
- [ ] `cd flutter_plugin/eye_assist_gaze && flutter pub get`
- [ ] `flutter analyze` → confirm **0 issues** (fix any Dart version lint differences if present).
- [ ] `flutter test` → confirm `test/gaze_engine_test.dart` and **`test/golden_parity_test.dart`** pass (`1e-5` numerical parity against `shared/golden_test_vectors.json`).

### Step 2 — Physical Android Device Verification
- [ ] Bootstrap `example/` (`cd example && flutter create --platforms=android,ios .`), place `face_landmarker.task` in `example/android/app/src/main/assets/face_landmarker.task`, set `minSdkVersion 24` and `CAMERA` permission, and run `flutter run` on a physical Android phone.
- [ ] Verify front-camera mirroring & sensor rotation: looking **left** moves cursor toward `x = 0.0`, **right** toward `x = 1.0`, **up** toward `y = 0.0`, **down** toward `y = 1.0`.
- [ ] Complete 9-point calibration and verify normal blinking, talking, face loss/recovery, `posture_drift` warning, and background/foreground `pause()`/`resume()`.
- [ ] Toggle **Diagnostic Mode** and record physical-phone 12-point accuracy, fixation jitter, FPS, and 10-minute thermal stability.

### Step 3 — Physical iOS Device Verification (macOS + Xcode)
- [ ] Add `face_landmarker.task` to Xcode `Runner` resources, set `NSCameraUsageDescription` in `Info.plist`, set `platform :ios, '13.0'`, and run `cd ios && pod install`.
- [ ] Verify clean Swift compilation against the resolved `MediaPipeTasksVision` pod and repeat the Step 2 physical-camera checks on an iPhone/iPad.

### Step 4 — End-to-End Virtual Keyboard Dwell Evaluation
- [ ] Once integrated into the Patient Mode virtual keyboard, measure true **key selection accuracy**, **false-selection rate** (especially during blinks and posture shifts), and **words/characters per minute** across target layouts.
