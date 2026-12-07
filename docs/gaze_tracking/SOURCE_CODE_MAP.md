# Source Code Map — File-by-File & Function-Level Reference

This map documents every source file, test file, and tool script in the Phase 1 Gaze Tracking subsystem, classifying each file by role (**Production Plugin**, **Python Reference / Prototype**, **Tests**, or **Tooling**) and current verification status.

---

## 1. Python Reference Engine & Prototype (`python_prototype/`)

Status: **Implemented & Verified** (`ruff check python_prototype`: 0 errors; `pytest python_prototype/tests -v`: `36/36` passed on Python `3.12.13`).

### Core Engine Modules (`python_prototype/eye_assist_gaze/`)

| File | Role | Key Classes / Functions | Responsibility & Module Connections |
| :--- | :---: | :--- | :--- |
| [models.py](../../python_prototype/eye_assist_gaze/models.py) | Reference | `CURRENT_PROFILE_VERSION` (`3`), `EXPECTED_FEATURE_DIM` (`6`), `TrackingState`, `GazePoint` (`to_json_dict`, `to_json`), `GazeTrackerConfig`, `RawFaceFeatures` (`to_dict`, `from_dict`), `CalibrationReport`, `CalibrationProfile` (`to_json_dict`, `from_json_dict`, `from_json`) | Defines all immutable data structures, schema v3 validation (rejects v1/v2 profiles with `ValueError`), and exact 4-field public JSON output contract. Imported by every engine module. |
| [feature_engineering.py](../../python_prototype/eye_assist_gaze/feature_engineering.py) | Reference | `FEATURE_DIM` (`6`), `ExtractedFeatures`, `extract_euler_from_matrix4x4()`, `extract_features()` | Projects iris centers (`468`, `473`) onto local 2D orthonormal eye-corner bases, fuses binocular eye ratios & blendshapes by visibility/openness weights `q1, q2`, and computes jaw-free upper-cranium diagnostics. Consumes `RawFaceFeatures`; feeds `ridge_calibrator.py`, `confidence.py`, and `engine.py`. |
| [ridge_calibrator.py](../../python_prototype/eye_assist_gaze/ridge_calibrator.py) | Reference | `DEFAULT_LAMBDA_GRID`, `FEATURE_MIN_STD`, `PENALTY_MULTIPLIERS_X`, `PENALTY_MULTIPLIERS_Y`, `CalibrationSample`, `_filter_target_outliers_mad()`, `_solve_weighted_ridge_unpenalized_intercept()`, `_compute_standardizer()`, `predict_from_profile()`, `RidgeCalibrator` (`reset`, `add_target_frames`, `fit`, `_select_lambda_logo_cv`) | Filters blink/occlusion frames and MAD outliers per target, runs LOGO-CV over 8 $\lambda$ candidates with differential penalties, fits unpenalized-intercept Ridge weights for X and Y, and computes median neutral posture envelope. Produces `(CalibrationProfile, CalibrationReport)`. |
| [one_euro_filter.py](../../python_prototype/eye_assist_gaze/one_euro_filter.py) | Reference | `_LowPassFilter`, `OneEuroFilter1D` (`filter`, `reset`, `reanchor`), `OneEuroFilter2D` (`filter`, `reset`, `reanchor`) | Velocity-adaptive low-pass smoothing (`min_cutoff=0.45`, `beta=0.35`, `d_cutoff=1.0`). `reanchor()` seeds clean pre-blink position with zero velocity on blink exit to eliminate unfiltered `alpha=1.0` spikes. Used by `engine.py`. |
| [confidence.py](../../python_prototype/eye_assist_gaze/confidence.py) | Reference | `is_blinking()`, `is_blink_cleared()`, `compute_posture_drift()`, `estimate_confidence()` | Implements 3-rule blink entry, adaptive baseline + vertical-velocity blink exit, jaw-free upper-cranium drift ratio + reason strings, and deterministic 5-component gated confidence scoring. Used by `engine.py`. |
| [engine.py](../../python_prototype/eye_assist_gaze/engine.py) | Reference | `GazeEngine` (`set_profile`, `reset_filter`, `_on_tracking_interrupted`, `process_frame`, `_update_open_eye_baseline`) | Orchestrates the complete stateful per-frame pipeline: face-loss/occlusion checks → feature extraction → blink state machine & 400 ms squint escape → 3-frame re-entry settling → posture drift hysteresis → Ridge prediction → One-Euro filter → confidence & state emission. |
| [evaluation.py](../../python_prototype/eye_assist_gaze/evaluation.py) | Evaluation | `TargetObservation`, `EvaluationSummary` (`to_json_dict`, `to_json`), `percentile()`, `compute_evaluation_summary()` | Computes normalized & pixel Euclidean error (`mean`, `median`, `P95`), axis errors (`meanX`, `meanY`), stationary fixation jitter, FPS, and latency statistics for unseen-target evaluation reports. |
| [mediapipe_source.py](../../python_prototype/eye_assist_gaze/mediapipe_source.py) | Prototype | `DEFAULT_MODEL_URL`, `ensure_face_landmarker_model()`, `MediaPipeWebcamSource` (`open`, `read_frame`, `close`) | Local OpenCV webcam capture (`640×480`, horizontally mirrored) + MediaPipe Tasks `FaceLandmarker` (`RunningMode.VIDEO`, monotonic timestamps) emitting `RawFaceFeatures`. |
| [mock_source.py](../../python_prototype/eye_assist_gaze/mock_source.py) | Testing | `generate_synthetic_face_features()`, `standard_calibration_grid()`, `evaluate_unseen_grid_points()` | Physically plausible synthetic landmark/blendshape generator supporting rigid 2D roll, X/Y shift, distance scale, squinting, blinking, and jaw pitch; also defines canonical interleaved 5/9-point calibration grids and 12-point unseen evaluation grid. |
| [__init__.py](../../python_prototype/eye_assist_gaze/__init__.py) | Package | Re-exports public Python engine symbols | Convenience package exports for scripts and tests. |

### Python Prototype & Diagnostic Scripts (`python_prototype/scripts/`)

| File | Role | Key Functions & CLI Flags | Responsibility |
| :--- | :---: | :--- | :--- |
| [run_webcam_prototype.py](../../python_prototype/scripts/run_webcam_prototype.py) | Prototype / Eval Harness | `_detect_screen_resolution()`, `run_prototype()`, `run_calibration()`, `run_evaluation()`, `main()` (`--camera-index`, `--fullscreen`, `--points`, `--save-profile`, `--load-profile`, `--eval-output`, `--print-json`, `--min-cutoff`, `--beta`, `--blink-threshold`, `--center-tolerance`) | Interactive fullscreen webcam prototype used for Runs #1–#5. Current Run #4/#5 clean evaluation harness uses a pre-allocated NumPy canvas, `900 ms` pre-capture settling, hidden live cursor during evaluation, `850 ms` sampling window, and full-loop FPS measurement. |
| [diagnose_blink.py](../../python_prototype/scripts/diagnose_blink.py) | Diagnostic Tooling | `main()` (`--profile`, `--output`, `--duration`) | Read-only webcam logger that replays an existing v3 profile while recording per-frame `blink_l/r`, `aspect_min`, `bino_v`, `bino_bs_v`, `raw_y`, `emit_y`, `state`, and `conf` to CSV (produced `reports/run3_jitter/blink_trace.csv`). |
| [export_golden_vectors.py](../../python_prototype/scripts/export_golden_vectors.py) | Parity Tooling | `build_golden_vectors()`, `main()` | Generates deterministic `shared/golden_test_vectors.json` (`schemaVersion: 3`, seeded RNG `42`) covering 9-point calibration + 15-frame inference sequence (normal tracking, talking/roll/shift, multi-frame blink + recovery, face loss + 3-frame settle, posture drift + auto-recovery). |

### Python Test Suite (`python_prototype/tests/` — 36 Tests Total, All Passing)

| Test File | Tests | What It Verifies |
| :--- | :---: | :--- |
| [test_blink_pipeline.py](../../python_prototype/tests/test_blink_pipeline.py) | 7 | Synthetic full blink lifecycle, pre-onset rollback, lagging blendshape caught by aspect drop, no false blinks on downward gaze/mild squint, Run #3 profile v3 compatibility, **replay of all 4 real blinks in `blink_trace.csv` (`max_y < 0.02`, mean reopen delay `<= 40 ms`)**, and post-blink new-target responsiveness (`<= 70 ms` exit, `<= 250 ms` 85% settle). |
| [test_posture_and_recovery.py](../../python_prototype/tests/test_posture_and_recovery.py) | 7 | Stationary-head calibration robustness, zero shift under talking jaw-pitch perturbation, 2D head-roll invariance, squint/open invariance, face-loss reset + 3-frame re-entry transient suppression, `POSTURE_DRIFT` blocking & auto-recovery, rejection of v1/v2 profiles. |
| [test_jitter_and_saccades.py](../../python_prototype/tests/test_jitter_and_saccades.py) | 4 | Binocular fusion jitter reduction under independent per-eye noise, v3 fixation stability improvement, v3 fast saccade responsiveness vs. naive low cutoff, blink/face-loss recovery under v3 filter. |
| [test_engine_end_to_end.py](../../python_prototype/tests/test_engine_end_to_end.py) | 4 | Exact 4-key JSON contract, blink hold state, zero confidence on face loss, head-pose drift confidence decay. |
| [test_ridge_calibrator.py](../../python_prototype/tests/test_ridge_calibrator.py) | 4 | Unseen-target generalization, MAD outlier rejection, JSON profile round-trip, minimum 4-target validation (`ValueError`). |
| [test_evaluation.py](../../python_prototype/tests/test_evaluation.py) | 3 | Percentile interpolation, normalized + pixel summary computation, empty observation validation. |
| [test_feature_engineering.py](../../python_prototype/tests/test_feature_engineering.py) | 3 | 6-dim feature vector shape/values, squint-invariant vertical ratio, identity 4×4 matrix Euler extraction. |
| [test_one_euro_filter.py](../../python_prototype/tests/test_one_euro_filter.py) | 3 | Fixation jitter suppression, faster saccade tracking with `beta`, 2D filter reset. |
| [test_golden_vectors.py](../../python_prototype/tests/test_golden_vectors.py) | 1 | Confirms `shared/golden_test_vectors.json` matches current Python v3 engine within `1e-6`. |

---

## 2. Flutter Production Plugin (`flutter_plugin/eye_assist_gaze/`)

Status: **Implemented & Code-Audited** (`flutter analyze`, `flutter test`, Gradle build, Xcode build, and physical device testing are **BLOCKED / PENDING** outside this workstation).

### Public API & Tracker Layer (`lib/`)

| File | Role | Key Symbols | Responsibility |
| :--- | :---: | :--- | :--- |
| [eye_assist_gaze.dart](../../flutter_plugin/eye_assist_gaze/lib/eye_assist_gaze.dart) | Production Barrel | Exports 15 library files (7 public API, 1 diagnostic, 7 internal) | Package entrypoint (`package:eye_assist_gaze/eye_assist_gaze.dart`). |
| [eye_gaze_tracker.dart](../../flutter_plugin/eye_assist_gaze/lib/src/eye_gaze_tracker.dart) | Production API | `EyeGazeTracker` | Abstract public contract consumed by Flutter Patient Mode. |
| [mediapipe_eye_gaze_tracker.dart](../../flutter_plugin/eye_assist_gaze/lib/src/mediapipe_eye_gaze_tracker.dart) | Production API | `MediaPipeEyeGazeTracker` | Connects `MethodChannel('com.eyeassist.gaze/methods')` and `EventChannel('com.eyeassist.gaze/features')` to Dart `GazeEngine` and `RidgeCalibrator`; exposes broadcast `gazeStream` and deduplicated `stateStream`. |
| [mock_eye_gaze_tracker.dart](../../flutter_plugin/eye_assist_gaze/lib/src/mock_eye_gaze_tracker.dart) | Production Emulator Aid | `MockEyeGazeTracker` (`setSimulatedTarget`, `enableAutoSweep`) | Camera-free drop-in implementation of `EyeGazeTracker` for emulator/UI keyboard development. |

### Models (`lib/src/models/`)

| File | Role | Key Symbols | Python Counterpart |
| :--- | :---: | :--- | :--- |
| [gaze_point.dart](../../flutter_plugin/eye_assist_gaze/lib/src/models/gaze_point.dart) | Public Model | `GazePoint` (`toJson`, `fromJson`) | `models.py::GazePoint` |
| [tracking_state.dart](../../flutter_plugin/eye_assist_gaze/lib/src/models/tracking_state.dart) | Public Model | `TrackingState` (`wireValue`, `isSafeForSelection`, `fromWireValue`) | `models.py::TrackingState` |
| [gaze_tracker_config.dart](../../flutter_plugin/eye_assist_gaze/lib/src/models/gaze_tracker_config.dart) | Public Model | `GazeTrackerConfig` (`toNativeMap`) | `models.py::GazeTrackerConfig` |
| [calibration_report.dart](../../flutter_plugin/eye_assist_gaze/lib/src/models/calibration_report.dart) | Public Model | `CalibrationReport` | `models.py::CalibrationReport` |
| [calibration_profile.dart](../../flutter_plugin/eye_assist_gaze/lib/src/models/calibration_profile.dart) | Internal Model | `kCurrentProfileVersion` (`3`), `kExpectedFeatureDim` (`6`), `CalibrationProfile` | `models.py::CalibrationProfile` |
| [raw_face_features.dart](../../flutter_plugin/eye_assist_gaze/lib/src/models/raw_face_features.dart) | Internal Model | `RawFaceFeatures` (`fromMap`) | `models.py::RawFaceFeatures` |

### Shared Dart v3 Engine (`lib/src/engine/`)

| File | Role | Key Symbols | Python Counterpart / Notes |
| :--- | :---: | :--- | :--- |
| [feature_engineering.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/feature_engineering.dart) | Production Engine | `kGazeFeatureDim` (`6`), `ExtractedFeatures`, `extractFeatures()` | Exact mirror of `feature_engineering.py`. |
| [matrix_math.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/matrix_math.dart) | Production Engine | `solveLinearSystem()`, `computeMedian()` | Pure-Dart Gaussian elimination with partial pivoting replacing `numpy.linalg.solve` (unexported internal helper). |
| [ridge_calibrator.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/ridge_calibrator.dart) | Production Engine | `kDefaultLambdaGrid`, `kFeatureMinStd`, `kPenaltyMultipliersX/Y`, `predictFromProfile()`, `RidgeCalibrator` | Exact mirror of `ridge_calibrator.py`. |
| [one_euro_filter.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/one_euro_filter.dart) | Production Engine | `OneEuroFilter1D`, `OneEuroFilter2D` (`filter`, `reset`, `reanchor`) | Exact mirror of `one_euro_filter.py`. |
| [confidence_estimator.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/confidence_estimator.dart) | Production Engine | `isBlinking()`, `isBlinkCleared()`, `computePostureDrift()`, `estimateConfidence()` | Exact mirror of `confidence.py`. |
| [gaze_engine.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/gaze_engine.dart) | Production Engine | `GazeEngine` (`setProfile`, `resetFilter`, `processFrame`) | Exact mirror of `engine.py`. |
| [evaluation_metrics.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/evaluation_metrics.dart) | Isolated Diagnostic | `TargetObservation`, `EvaluationSummary`, `computePercentile()`, `computeEvaluationSummary()` | Isolated from production `GazeEngine`; adds optional caller-configured `diagnosticHitRadiusNorm` (`null` by default). |

### Native Mobile Bridges (`android/`, `ios/`), Example Harness & Dart Tests

| File | Role | Key Classes / Functions | Responsibility |
| :--- | :---: | :--- | :--- |
| [EyeAssistGazePlugin.kt](../../flutter_plugin/eye_assist_gaze/android/src/main/kotlin/com/eyeassist/gaze/EyeAssistGazePlugin.kt) | Android Native | `EyeAssistGazePlugin` (`onMethodCall`, `onListen`, `onCancel`, `ActivityAware`) | Binds Flutter platform channels and Android `LifecycleOwner` activity to `FaceLandmarkerController`. |
| [FaceLandmarkerController.kt](../../flutter_plugin/eye_assist_gaze/android/src/main/kotlin/com/eyeassist/gaze/FaceLandmarkerController.kt) | Android Native | `FaceLandmarkerController` (`initialize`, `start`, `processImageProxy`, `pause`, `resume`, `stop`, `dispose`) | Runs CameraX `640×480` front capture, upright rotation + horizontal mirror, and MediaPipe `LIVE_STREAM` with GPU→CPU fallback. |
| [FeaturePacketMapper.kt](../../flutter_plugin/eye_assist_gaze/android/src/main/kotlin/com/eyeassist/gaze/FeaturePacketMapper.kt) | Android Native | `FeaturePacketMapper` (`emptyPacket`, `toPacket`, `extractEulerFromMatrix4x4`) | Maps Android MediaPipe result + column-major 4×4 matrix to the 33-field Dart packet. |
| [EyeAssistGazePlugin.swift](../../flutter_plugin/eye_assist_gaze/ios/Classes/EyeAssistGazePlugin.swift) | iOS Native | `EyeAssistGazePlugin` (`register`, `handle`, `onListen`, `onCancel`) | Binds Flutter platform channels on iOS to Swift `FaceLandmarkerController`. |
| [FaceLandmarkerController.swift](../../flutter_plugin/eye_assist_gaze/ios/Classes/FaceLandmarkerController.swift) | iOS Native | `FaceLandmarkerController` (`initialize`, `start`, `captureOutput`, `faceLandmarker(didFinishDetection:)`) | Runs AVFoundation `.vga640x480` front capture (`isVideoMirrored = true`) and `MediaPipeTasksVision` `.liveStream`. |
| [FeaturePacketMapper.swift](../../flutter_plugin/eye_assist_gaze/ios/Classes/FeaturePacketMapper.swift) | iOS Native | `FeaturePacketMapper` (`emptyPacket`, `toPacket`, `extractEulerFromTransformMatrix`) | Maps iOS `FaceLandmarkerResult` + `mat.value(atRow:column:)` matrix to the 33-field Dart packet. |
| [example/lib/main.dart](../../flutter_plugin/eye_assist_gaze/example/lib/main.dart) | Dev Harness | `EyeAssistHarnessApp`, `GazeHarnessPage` | Standalone developer app separating Normal Live Tracking Mode from optional Diagnostic Mode (`_diagnosticMode = false` by default). |
| [gaze_engine_test.dart](../../flutter_plugin/eye_assist_gaze/test/gaze_engine_test.dart) | Dart Tests | Unit tests for `GazePoint`, `OneEuroFilter2D`, `MockEyeGazeTracker`, `EvaluationMetrics`, v3 profile versioning, `isSafeForSelection`, and `GazeTrackerConfig` defaults | Pending `flutter test` execution on Flutter workstation. |
| [golden_parity_test.dart](../../flutter_plugin/eye_assist_gaze/test/golden_parity_test.dart) | Dart Parity Test | Replays `shared/golden_test_vectors.json` (`schemaVersion: 3`) | Verifies Dart vs. Python numerical parity (`1e-6` features/CV, `1e-5` weights & outputs); pending `flutter test`. |
