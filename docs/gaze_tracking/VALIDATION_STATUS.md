# Validation Status — Honest Verification Matrix

This document strictly distinguishes what has been **executed and verified**, what has been **code-audited only**, and what remains **blocked or pending** on external toolchains and physical hardware.

> [!CAUTION]
> **Strict Academic & Engineering Honesty Rule:** No test is marked PASSED unless it actually executed and succeeded in this workspace. Unexecuted Flutter/Dart checks are marked **BLOCKED (toolchain unavailable locally)** and physical mobile device tests are marked **PENDING**.

---

## 1. Comprehensive Validation Matrix

| Verification Area | Status | Evidence / Exact Scope | What Remains Unverified |
| :--- | :---: | :--- | :--- |
| **Python Automated Test Suite** | **PASSED** | `.\.venv\Scripts\pytest.exe python_prototype\tests -v` → **`36 / 36` passed** (`0.73 s`, Python `3.12.13`, `pytest 9.2.0`), covering features, Ridge calibration, MAD outlier rejection, One-Euro smoothing, posture drift, jaw/roll/squint invariance, face loss/re-entry, blink lifecycle, and golden vectors. | Synthetic & recorded trace coverage only; does not replace multi-user mobile testing. |
| **Python Static Lint** | **PASSED** | `ruff check python_prototype` → **`0` errors**. | — |
| **Recorded Real-Blink Trace Replay** | **PASSED** | `test_real_recorded_blink_trace_has_zero_post_blink_downward_spike` replays all **156 real frames / 4 natural blinks** from [blink_trace.csv](../../reports/run3_jitter/blink_trace.csv): max emitted `y = 0.0011` (`< 0.02`, zero downward jump), mean reopen-to-tracking delay = **`32.0 ms`** (`<= 40 ms`). | Recorded on 1 user / 1 desktop webcam at `30 FPS`. |
| **Golden Vector Validation (Python)** | **PASSED** | `test_golden_vectors.py` verifies `shared/golden_test_vectors.json` (`schemaVersion: 3`) matches Python v3 engine within `1e-6`. | Python side verified only. |
| **Dart Static Analysis (`flutter analyze`)** | **BLOCKED** | **Not executed** — Flutter/Dart SDK is not installed on this Windows host. | Must run `cd flutter_plugin/eye_assist_gaze && flutter analyze` on Flutter workstation. |
| **Dart Unit Tests (`gaze_engine_test.dart`)** | **BLOCKED** | **Code-audited only** — not executed locally (no Flutter SDK). | Must run `flutter test test/gaze_engine_test.dart`. |
| **Python ↔ Dart Numerical Parity (`golden_parity_test.dart`)** | **BLOCKED (Code-Audited)** | Dart engine (`feature_engineering.dart`, `ridge_calibrator.dart`, `matrix_math.dart`, `one_euro_filter.dart`, `confidence_estimator.dart`, `gaze_engine.dart`) mirrored line-for-line to Python v3 and wired to `golden_test_vectors.json` (`1e-6` features/CV, `1e-5` weights/outputs), **but not yet executed**. | Must run `flutter test test/golden_parity_test.dart` to confirm numerical parity empirically. |
| **Desktop Webcam Real-World Testing (Runs #1–#5)** | **VERIFIED (Limited Scope)** | Executed on Windows 11 laptop (`1920×1080` monitor, built-in `640×480` RGB webcam, single user). Frozen v3 clean protocol (Runs #4 & #5): **`0.1007` and `0.0922`** unseen normalized mean error (`meanX: 3.2–4.4%`, `meanY: 8.1–8.7%`), **`15.45–27.43 px`** jitter, **`29.98–29.99 FPS`**, **`28.17–28.42 ms`** mean latency. | Only **1 user**, **1 laptop camera**, **2 clean sessions**, **12 interior point targets**, indoor lighting, no eyeglasses matrix. |
| **Android Build & Physical-Device Testing** | **PENDING (Code-Audited)** | Kotlin bridge (`EyeAssistGazePlugin.kt`, `FaceLandmarkerController.kt`, `FeaturePacketMapper.kt`, `build.gradle`) audited for channel names, column-major 4×4 matrix extraction, upright rotation + mirroring, and GPU→CPU fallback. **Never compiled by Gradle or run on Android hardware.** | Gradle build, `tasks-vision:0.10.21` runtime API compatibility, front-camera rotation/mirroring across vendors, GPU delegate stability, FPS, latency, thermals, and mobile accuracy. |
| **iOS Build & Physical-Device Testing** | **PENDING (Code-Audited)** | Swift bridge (`EyeAssistGazePlugin.swift`, `FaceLandmarkerController.swift`, `FeaturePacketMapper.swift`, `eye_assist_gaze.podspec`) audited for `AVFoundation`, monotonic `systemUptime`, explicit `(row, col)` matrix access, and `Bundle.main` asset lookup. **Never compiled in Xcode or run on iOS hardware.** | CocoaPods resolution of unpinned `MediaPipeTasksVision`, Swift 5.9 compilation, camera orientation/mirroring, iOS FPS/thermals, and mobile accuracy. |
| **Real Patient Mode Virtual Keyboard Dwell Accuracy** | **NOT YET MEASURED** | Phase 1 scope stopped at normalized `(x, y)` gaze output; virtual keyboard UI & dwell timers are owned by the Flutter developer. | Key selection hit rate, false-positive rate (especially during blinks/drift), typing speed (WPM/CPM), and optimal grid size on mobile screens. |

---

## 2. Classification of Evidence Types Used in This Documentation

To prevent any confusion during supervisor review or defense:

1. **Synthetic / Unit-Test Evidence:** Proves mathematical invariants (e.g., exact 2D roll invariance, zero shift under synthetic jaw pitch, MAD outlier rejection, One-Euro saccade responsiveness, `7×7` Ridge generalization).
2. **Recorded Real-Sensor Trace Evidence:** `reports/run3_jitter/blink_trace.csv` (156 real webcam frames capturing 4 real blinks) proves zero post-blink downward jump and `32.0 ms` mean recovery latency on real MediaPipe outputs.
3. **Live Real-Webcam Evidence:** Runs #1–#5 (`reports/run1_baseline/` through `reports/run5_reproducibility/`) prove end-to-end real-time behavior on a standard RGB laptop camera—including uncovering and resolving real failures that synthetic tests alone did not predict.
4. **Code-Audited Only (Unverified Execution):** Dart plugin implementation, Dart tests, and Android/iOS native bridges.
5. **Unmeasured / Pending:** Physical Android/iOS mobile performance and real Patient Mode virtual-keyboard dwell accuracy.
