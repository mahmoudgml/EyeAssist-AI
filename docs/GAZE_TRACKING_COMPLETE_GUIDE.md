# Phase 1 — Gaze Tracking Complete Technical Guide (Schema v3)

**Status:** Frozen & Handed Off for Flutter Integration  
**Python Reference Package:** [python_prototype/eye_assist_gaze/](../python_prototype/eye_assist_gaze/)  
**Flutter Production Plugin:** [flutter_plugin/eye_assist_gaze/](../flutter_plugin/eye_assist_gaze/)  
**Parity Fixture:** [shared/golden_test_vectors.json](../shared/golden_test_vectors.json) (`schemaVersion: 3`)

---

## 1. Runtime Architecture (No HTTP API Required)

Phase 1 runs **100% on-device** with **no backend server and no HTTP/REST API**.

- **In Production (Android & iOS):** The Flutter host app embeds the `eye_assist_gaze` plugin directly. Native platform bridges (**Kotlin + CameraX** on Android, **Swift + AVFoundation** on iOS) run **Google MediaPipe Face Landmarker** (`face_landmarker.task`) on each front-camera frame, extract compact facial/iris feature packets, and stream them over a Flutter `EventChannel` to the **Dart v3 Gaze Engine**, which emits `Stream<GazePoint>` directly to Patient Mode UI.
- **In Development / Research (PC Webcam):** `python_prototype/` mirrors the exact same v3 math in Python (`OpenCV` + `mediapipe`) for rapid webcam calibration, unseen-target evaluation, blink diagnostics, and exporting deterministic golden parity vectors (`shared/golden_test_vectors.json`) verified against Dart.

```mermaid
flowchart LR
    Cam["Front Camera\n(CameraX / AVFoundation / OpenCV)"] --> MP["MediaPipe Face Landmarker\n(478 Landmarks + 52 Blendshapes)"]
    MP --> Packet["RawFaceFeatures\n(EventChannel / Python dataclass)"]
    Packet --> FE["1. Feature Engineering\n(6-Feature Binocular Vector)"]
    FE --> Cal["2. Differential Ridge Calibration\n(Scale-Floored Standardization)"]
    Cal --> Filter["3. Velocity-Adaptive One-Euro Filter\n(minCutoff=0.45Hz, beta=0.35)"]
    Filter --> Safety["4. Safety & State Machine\n(Blink Freeze, Drift, Re-entry)"]
    Safety --> Out["GazePoint\n(x, y, confidence, trackingState, isSelectionSafe)"]
```

---

## 2. Core v3 Algorithms & Engineering Decisions

1. **6-Feature Binocular Roll/Jaw/Squint-Invariant Feature Vector (`feature_engineering.py` / `feature_engineering.dart`):**
   - Extracts `[gazeX, gazeY, headYaw, headRoll, faceCenterX, faceCenterY]`.
   - Eye-in-head iris offsets are normalized by eye width/height, rotated by head roll, and averaged binocularly.
   - **Why `headPitch` was removed (Run #1 → Run #2):** Jaw movement (speaking/yawning) corrupted vertical pitch; replacing it with `faceCenterX` / `faceCenterY` and binocular iris-vertical ratio eliminated jaw-induced cursor jumps.
2. **Scale-Floored Differential Ridge Regression (`ridge_calibrator.py` / `ridge_calibrator.dart`):**
   - Fits independent X and Y Ridge models over a 9-point calibration grid using Leave-One-Out Cross-Validation (LOOCV) to select regularization `lambdaX` and `lambdaY`.
   - Applies a **scale floor** on feature standard deviations so near-constant head-pose features during calibration cannot explode weights during live tracking.
3. **Velocity-Adaptive One-Euro Filter (`one_euro_filter.py` / `one_euro_filter.dart`):**
   - Configured with `minCutoff = 0.45 Hz`, `beta = 0.35`, `dCutoff = 1.0 Hz`.
   - Smooths fixation micro-jitter while preserving fast saccadic responsiveness when the patient shifts gaze across the keyboard.
4. **Blink-Onset Freeze & Fast Reopening Recovery (`engine.py` / `gaze_engine.dart`):**
   - Detects blink via MediaPipe `eyeBlinkLeft` / `eyeBlinkRight` blendshapes (`blinkThreshold = 0.45`) and **immediately freezes** the cursor (`trackingState = blinking`, `isSelectionSafe = false`) so eyelid closure never drags the cursor downward.
   - Recovers in **`2` frames / `15 ms`** upon eye reopening (`blinkRecoveryFrames = 2`).
5. **Jaw-Free Posture Drift & 3-Frame Face Re-Entry Settling:**
   - Monitors head yaw, roll, inter-ocular scale, and face-center displacement against the calibrated neutral baseline (`postureDrift` state disables selection safety when the patient shifts significantly out of calibration posture).
   - After face loss (`faceLost`), requires **3 consecutive valid frames** of settling before restoring `tracking` + `isSelectionSafe = true`.
6. **Confidence Estimation (`confidence.py` / `confidence_estimator.dart`):**
   - Combines landmark presence, eye openness, head-pose deviation, and calibration residual into a `[0.0, 1.0]` confidence score (`minSelectionConfidence = 0.55`).

---

## 3. Complete Python ↔ Dart ↔ Native Source Code Map

| Responsibility | Python Reference (`python_prototype/`) | Flutter / Dart Plugin (`flutter_plugin/eye_assist_gaze/`) | Classification |
| :--- | :--- | :--- | :--- |
| **Data Models** | `eye_assist_gaze/models.py` | `lib/src/models/{gaze_point,tracking_state,calibration_profile,calibration_report,gaze_tracker_config,raw_face_features}.dart` | Production |
| **Feature Extraction** | `eye_assist_gaze/feature_engineering.py` | `lib/src/engine/feature_engineering.dart` | Production |
| **Ridge Calibration** | `eye_assist_gaze/ridge_calibrator.py` | `lib/src/engine/ridge_calibrator.dart` + `matrix_math.dart` | Production |
| **One-Euro Filter** | `eye_assist_gaze/one_euro_filter.py` | `lib/src/engine/one_euro_filter.dart` | Production |
| **Confidence** | `eye_assist_gaze/confidence.py` | `lib/src/engine/confidence_estimator.dart` | Production |
| **Main Engine & FSM** | `eye_assist_gaze/engine.py` | `lib/src/engine/gaze_engine.dart` | Production |
| **Public Tracker API** | `eye_assist_gaze/mediapipe_source.py`, `mock_source.py` | `lib/eye_assist_gaze.dart`, `lib/src/{eye_gaze_tracker,mediapipe_eye_gaze_tracker,mock_eye_gaze_tracker}.dart` | Production |
| **Android Bridge** | *(N/A)* | `android/src/main/kotlin/com/eyeassist/gaze/{EyeAssistGazePlugin,FaceLandmarkerController,FeaturePacketMapper}.kt` | Production |
| **iOS Bridge** | *(N/A)* | `ios/Classes/{EyeAssistGazePlugin,FaceLandmarkerController,FeaturePacketMapper}.swift` | Production |
| **Diagnostic Metrics** | `eye_assist_gaze/evaluation.py` | `lib/src/engine/evaluation_metrics.dart` *(isolated from Patient Mode)* | Diagnostic |
| **Scripts & Example** | `scripts/{run_webcam_prototype,diagnose_blink,export_golden_vectors}.py` | `example/lib/main.dart` *(Normal Live Mode + isolated Diagnostic Mode)* | Tooling / Harness |
| **Automated Tests** | `tests/test_*.py` (**36 tests**) | `test/{gaze_engine_test,golden_parity_test}.dart` | Testing |

---

## 4. Model Assets & Loading Paths

- **Required Model Binary:** [models/face_landmarker.task](../models/face_landmarker.task) (Google MediaPipe Face Landmarker with blendshapes).
- **Python Prototype Path:** Loaded via `--model-path models/face_landmarker.task` in `run_webcam_prototype.py`.
- **Android Host App Placement:** Copy `face_landmarker.task` into `android/app/src/main/assets/face_landmarker.task` and declare `<uses-permission android:name="android.permission.CAMERA" />`.
- **iOS Host App Placement:** Bundle `face_landmarker.task` in Xcode Runner Resources (`Copy Bundle Resources`) and add `NSCameraUsageDescription` to `Info.plist`.

---

## 5. Flutter Integration Contract (Public API)

Host apps should import `package:eye_assist_gaze/eye_assist_gaze.dart` and interact with:
- **Tracker Interface:** `EyeGazeTracker` (implemented by `MediaPipeEyeGazeTracker` for camera tracking and `MockEyeGazeTracker` for UI testing without a camera).
- **Lifecycle Methods:**
  - `Future<void> initialize(GazeTrackerConfig config)`
  - `Future<void> startTracking()` / `Future<void> stopTracking()`
  - `Future<CalibrationReport> startCalibration(List<CalibrationTarget> targets, ...)`
  - `String exportCalibrationProfile()` / `Future<void> importCalibrationProfile(String json)`
  - `Stream<GazePoint> get gazeStream`
  - `Future<void> dispose()`
- **Output Data Class (`GazePoint`):**
  - `x`, `y` (`double` in `[0.0, 1.0]` normalized screen coordinates)
  - `confidence` (`double` in `[0.0, 1.0]`)
  - `timestamp` (`int` epoch ms)
  - `trackingState` (`TrackingState`: `uncalibrated`, `calibrating`, `tracking`, `blinking`, `faceLost`, `postureDrift`, `error`)
  - `isSelectionSafe` (`bool` — **must be `true`** before advancing virtual-keyboard dwell timers)

---

## 6. Known Limitations & Validation Boundaries

- **Verified:** All `36/36` Python unit/parity/end-to-end tests, `ruff` lint (`0` issues), and 5 live PC webcam evaluation runs (Runs #1–#5).
- **Pending External Validation:** Flutter SDK `flutter analyze` / `flutter test` execution and physical Android/iOS camera validation (documented in [AI_TESTING_AND_BENCHMARK_REPORT.md](AI_TESTING_AND_BENCHMARK_REPORT.md)).
- **Physical Constraints:** Gaze hit-rate on calibration/eval targets (`hitRadiusNorm` configurable) is distinct from real virtual-keyboard dwell accuracy; strong backlight, glasses glare, or large head shifts trigger `postureDrift` and require quick recalibration.

For deeper mathematical derivations and examiner Q&A, see [docs/gaze_tracking/README.md](gaze_tracking/README.md).
