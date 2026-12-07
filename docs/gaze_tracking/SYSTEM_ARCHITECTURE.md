# System Architecture — Complete Technical Pipeline (Schema v3)

This document details the complete end-to-end architecture of the EyeAssist Phase 1 Gaze Tracking subsystem, from front-camera frame acquisition through normalized screen coordinates and Flutter streams.

---

## 1. End-to-End Signal Pipeline

```mermaid
flowchart TD
    A["1. Front RGB Camera\n640x480 @ 30 FPS\nMirrored & Upright"] --> B["2. MediaPipe Face Landmarker\nface_landmarker.task (~3.8 MB)\n478 landmarks + 52 blendshapes + 4x4 matrix"]
    B --> C["3. Compact Packet Extraction\nRawFaceFeatures (33 numeric fields)\n10 eye/iris points + 10 blendshapes + Euler angles"]
    C --> D{"Face detected &\nmin(eyeW) >= 0.012?"}
    D -- "No face" --> S1["TrackingState.noFaceDetected\nconf = 0.0 | reset filter | arm 3-frame settle"]
    D -- "Occluded / too small" --> S2["TrackingState.lowLightOrOccluded\nconf = 0.0 | reset filter | arm 3-frame settle"]
    D -- "Yes" --> E["4. Feature Engineering\nLocal 2D eye-corner orthonormal bases\nVisibility/openness binocular fusion -> 6-dim vector"]
    E --> F{"5. Blink Gate\nOnset / Closure / Reopening\nHysteresis + 2-frame/15ms settle"}
    F -- "Blinking / Settling" --> S3["TrackingState.blinking\nFreeze at _preBlinkAnchor\nconf = 0.25 (<=350ms) or 0.05"]
    F -- "Cleared (on exit)" --> F2["OneEuroFilter2D.reanchor()\nat _lastValidX, _lastValidY (zero velocity)"]
    F -- "Open" --> G{"6. Re-entry Settle\n3 valid frames after loss?"}
    F2 --> G
    G -- "Frames 1-2" --> S4["TrackingState.lowLightOrOccluded\nHold last (x, y) | conf = 0.20"]
    G -- "Settled" --> H{"Calibrated\n(v3 profile active)?"}
    H -- "No" --> U1["Heuristic fallback\nOne-Euro filter -> TrackingState.uncalibrated\nconf <= 0.40"]
    H -- "Yes" --> I["7. Jaw-Free Posture Drift Check\nUpper-cranium shift, IOD scale, yaw/roll\n(excludes jaw-coupled pitch)"]
    I --> J["8. Ridge Regression Prediction\nStandardize (scale-floored) -> dot(weightsX, weightsY)\nClamp to [0.0, 1.0]"]
    J --> K["9. One-Euro Adaptive Filter\nminCutoff=0.45 Hz, beta=0.35, dCutoff=1.0 Hz"]
    K --> L["10. Confidence Estimator\nVisibility + Openness + Eye Agreement +\nPosture + Cal CV Score"]
    L --> M{"In Posture Drift?"}
    M -- "Yes" --> S5["TrackingState.postureDrift\nconf = min(conf, 0.25) | isSafeForSelection = false\nExpose lastDriftReason"]
    M -- "No" --> S6["TrackingState.tracking\nGazePoint(x, y, confidence, timestamp)\nisSafeForSelection = true"]
```

---

## 2. Stage-by-Stage Responsibilities, Inputs & Outputs

### Stage 1 — Camera Capture & Native Bridges
- **Responsibility:** Acquire front-facing RGB frames at target `640×480` resolution and `<= targetFps` (default `30 FPS`), apply upright rotation and horizontal mirroring so viewer-left corresponds to `x = 0.0`, and enforce monotonic timestamps required by MediaPipe streaming modes.
- **Implementations:**
  - **Python Prototype (Verified):** [MediaPipeWebcamSource](../../python_prototype/eye_assist_gaze/mediapipe_source.py#L28-L178) using OpenCV `cv2.VideoCapture` + `cv2.flip(frame, 1)` + `RunningMode.VIDEO`.
  - **Android Native Bridge (Code-Audited, Pending Device):** [FaceLandmarkerController.kt](../../flutter_plugin/eye_assist_gaze/android/src/main/kotlin/com/eyeassist/gaze/FaceLandmarkerController.kt) using CameraX `ImageAnalysis` (`STRATEGY_KEEP_ONLY_LATEST`, `RGBA_8888`, `postRotate` + `postScale(-1f, 1f)`) + `RunningMode.LIVE_STREAM` with GPU-to-CPU fallback.
  - **iOS Native Bridge (Code-Audited, Pending Device):** [FaceLandmarkerController.swift](../../flutter_plugin/eye_assist_gaze/ios/Classes/FaceLandmarkerController.swift) using `AVCaptureSession` (`.vga640x480`, `kCVPixelFormatType_32BGRA`, `isVideoMirrored = true`) + `RunningMode.liveStream` with `ProcessInfo.processInfo.systemUptime` monotonic timestamps.
- **Input:** Raw front RGB camera buffer.
- **Output:** Upright, horizontally mirrored image frame passed directly in memory to MediaPipe (never written to disk or sent across Flutter channels).

### Stage 2 — MediaPipe Face Landmarker (`face_landmarker.task`)
- **Responsibility:** Detect a single face (`numFaces = 1`) and regress 478 normalized 3D landmarks (including iris centers `468` and `473`), 52 ARKit-compatible blendshapes, and a 4×4 facial transformation matrix (`minFaceDetectionConfidence = 0.5`, `minFacePresenceConfidence = 0.5`, `minTrackingConfidence = 0.5`).
- **Input:** Upright mirrored RGB/BGRA image + monotonic timestamp.
- **Output:** `FaceLandmarkerResult` containing landmarks, blendshapes, and transformation matrix.

### Stage 3 — Compact Feature Packet Extraction (`RawFaceFeatures`)
- **Responsibility:** Distill MediaPipe's full output into a uniform 33-field cross-platform numeric packet (`RawFaceFeatures`) containing:
  - **Eye 1 (viewer-left / subject-right):** outer `33`, inner `133`, upper lid `159`, lower lid `145`, iris `468` (10 floats).
  - **Eye 2 (viewer-right / subject-left):** inner `362`, outer `263`, upper lid `386`, lower lid `374`, iris `473` (10 floats).
  - **10 eye blendshapes:** `eyeBlinkLeft/Right`, `eyeLookIn/Out/Up/DownLeft/Right` (10 floats).
  - **3D head Euler angles:** `headYaw`, `headPitch`, `headRoll` in radians extracted consistently across row-major Python (`matrix_flat`) and column-major Android (`m[col * 4 + row]`) / iOS (`mat.value(atRow:column:)`) 4×4 matrices (3 floats).
  - Plus `timestampMs` and `faceDetected`.
- **Implementations:** [mediapipe_source.py](../../python_prototype/eye_assist_gaze/mediapipe_source.py#L116-L170), [FeaturePacketMapper.kt](../../flutter_plugin/eye_assist_gaze/android/src/main/kotlin/com/eyeassist/gaze/FeaturePacketMapper.kt), [FeaturePacketMapper.swift](../../flutter_plugin/eye_assist_gaze/ios/Classes/FeaturePacketMapper.swift).

### Stage 4 — Binocular Feature Engineering (`FEATURE_DIM = 6`)
- **Responsibility:** Project each iris center onto its eye's own **2D orthonormal eye-corner coordinate frame** $(\vec{u}, \vec{v})$ scaled by eye width, then fuse left and right eyes via visibility/openness weights $q_i = w_i \cdot \max(0.20, 1 - \text{blink}_i)$ into a 6-dimensional vector:
  `[bino_u, bino_v, bino_bs_h, bino_bs_v, head_yaw, upper_face_roll]`.
- Also outputs upper-cranium diagnostics (`eye1_width`, `eye2_width`, `eye1_aspect_ratio`, `eye2_aspect_ratio`, `face_center_x`, `face_center_y`, `upper_face_roll`, `inter_ocular_dist`, `eye_h_disagreement`, `eye_v_disagreement`) used exclusively for quality gating, blink detection, confidence scoring, and posture drift—not regression.
- **Files:** [feature_engineering.py](../../python_prototype/eye_assist_gaze/feature_engineering.py), [feature_engineering.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/feature_engineering.dart).

### Stage 5 — Calibration & Differential Ridge Regression (`CalibrationProfile` v3)
- **Responsibility:** During guided calibration (default interleaved 9-point grid; 5-point also supported), collect non-blink frames per target, remove saccade outliers via per-target MAD (`2.5 × 1.4826 × MAD`), compute scale-floored feature standardizers (`FEATURE_MIN_STD`), select optimal regularization $\lambda_x, \lambda_y \in \{0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0\}$ via Leave-One-Target-Group-Out cross-validation (LOGO-CV) with axis-specific differential penalty multipliers, fit separate X and Y linear Ridge models with unpenalized intercepts, and record the median neutral upper-cranium posture envelope.
- **Files:** [ridge_calibrator.py](../../python_prototype/eye_assist_gaze/ridge_calibrator.py), [ridge_calibrator.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/ridge_calibrator.dart), [matrix_math.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/matrix_math.dart).

### Stage 6 — Blink Detection, Freeze & Reopening Hysteresis
- **Responsibility:** Detect blink onset via three complementary rules (static closure, rapid 1-frame rise, or >42% relative eye-height collapse), roll back and freeze `(x, y)` at `_preBlinkAnchor` (last clean frame where `maxBlink < 0.22`), hold `TrackingState.blinking` until eyes reopen to `>= 85%` of rolling open-eye aspect baseline with relaxed blink and stable vertical iris velocity (`|Δbino_v| <= 0.015`) across `2` consecutive frames spanning `>= 15 ms`, then call `OneEuroFilter2D.reanchor()` to resume without an unfiltered `alpha = 1.0` spike.
- **Files:** [confidence.py](../../python_prototype/eye_assist_gaze/confidence.py), [engine.py](../../python_prototype/eye_assist_gaze/engine.py), [confidence_estimator.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/confidence_estimator.dart), [gaze_engine.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/gaze_engine.dart).

### Stage 7 — Face Loss, Occlusion & Re-Entry Settling
- **Responsibility:** When `faceDetected == false` (`no_face_detected`) or `min(eye1_width, eye2_width) < 0.012` (`low_light_or_occluded`), reset the One-Euro filter, emit `confidence = 0.0`, and arm a 3-frame re-entry gate (`reentry_settle_frames = 3`) so the first 2 frames as a user re-enters the camera border are held at `low_light_or_occluded` (`confidence = 0.20`) before resetting and unlocking clean tracking on frame 3.

### Stage 8 — Jaw-Free Posture Drift Detection
- **Responsibility:** Compare current upper-cranium position (`face_center_x`, `face_center_y`), camera distance proxy (`inter_ocular_dist`), and rotation (`head_yaw`, `upper_face_roll`) against the calibration neutral envelope—deliberately excluding jaw-coupled `head_pitch` so talking does not trigger drift. Enters `TrackingState.posture_drift` immediately at `drift_ratio >= 1.6` or after `1500 ms` sustained at `>= 1.0`, caps `confidence <= 0.25`, blocks selection, surfaces `lastDriftReason`, and auto-recovers when `drift_ratio < 0.85`.

### Stage 9 — Velocity-Adaptive One-Euro Filtering
- **Responsibility:** Smooth clamped Ridge predictions `(raw_x, raw_y)` independently per axis using `OneEuroFilter2D(minCutoff=0.45, beta=0.35, dCutoff=1.0)`—suppressing high-frequency stationary jitter during dwell fixation while raising cutoff bandwidth dynamically during fast intentional eye jumps (saccades).
- **Files:** [one_euro_filter.py](../../python_prototype/eye_assist_gaze/one_euro_filter.py), [one_euro_filter.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/one_euro_filter.dart).

### Stage 10 — Deterministic Confidence Estimation & Flutter API Emission
- **Responsibility:** Compute composite reliability score in `[0.0, 1.0]` combining eye visibility (`0.20`), eye openness (`0.25`), inter-eye consistency (`0.15`), posture proximity (`0.30`), and calibration CV quality (`0.10`), gated multiplicatively by `min(visibility, posture)`.
- Emit `GazePoint` onto `gazeStream` and deduplicated state changes onto `stateStream` through [MediaPipeEyeGazeTracker](../../flutter_plugin/eye_assist_gaze/lib/src/mediapipe_eye_gaze_tracker.dart).

---

## 3. Architecture Across Python, Dart, and Native Mobile Layers

```mermaid
flowchart LR
    subgraph Py["Python Reference & Prototyping Layer (Verified)"]
        PYSRC["MediaPipeWebcamSource\nOpenCV + MediaPipe Python"]
        PYENG["Python v3 GazeEngine\n& RidgeCalibrator (NumPy)"]
        PYTST["36 pytest Tests +\nRuns #1-#5 Webcam Eval"]
        PYSRC --> PYENG --> PYTST
    end

    GV["shared/golden_test_vectors.json\n(schemaVersion: 3)\nDeterministic Parity Contract"]
    PYENG -->|"export_golden_vectors.py"| GV

    subgraph Flt["Flutter Production Plugin: eye_assist_gaze (Code-Audited)"]
        AND["Android Native\nKotlin + CameraX +\ntasks-vision:0.10.21"]
        IOS["iOS Native\nSwift + AVFoundation +\nMediaPipeTasksVision"]
        DART["Shared Dart v3 GazeEngine\n& Pure-Dart RidgeCalibrator"]
        API["Public EyeGazeTracker API\nMediaPipeEyeGazeTracker /\nMockEyeGazeTracker"]
        DTST["Dart Unit & Golden Parity Tests\n(BLOCKED locally: no Flutter SDK)"]
        AND -->|"EventChannel"| DART
        IOS -->|"EventChannel"| DART
        DART --> API
        GV -->|"golden_parity_test.dart (1e-5)"| DTST
    end
```

### Why Three Layers Exist and How They Differ

| Layer | Purpose | Math & Dependencies | Current Verification Status |
| :--- | :--- | :--- | :--- |
| **Python Prototype (`python_prototype/`)** | Fast algorithm R&D, live desktop webcam evaluation (Runs #1–#5), blink forensic logging, automated regression testing, and golden-vector generation. | Uses `numpy` for Ridge linear solves (`np.linalg.solve`), `mediapipe` (`VIDEO` mode), and `opencv-python`. | **Implemented & Verified** (`36/36` `pytest`, `0` `ruff` errors, real Windows webcam Runs #1–#5). |
| **Shared Dart Engine (`flutter_plugin/.../lib/src/engine/`)** | Single cross-platform production gaze engine executed identically on both Android and iOS so calibration/filtering math is never duplicated in Kotlin and Swift. | Zero native math dependencies—replaces NumPy with a pure-Dart Gaussian elimination solver with partial pivoting ([matrix_math.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/matrix_math.dart)) solving small `7×7` normal equations. | **Implemented & Code-Audited** (mirrored line-for-line to Python v3; `flutter analyze` and `flutter test` **BLOCKED** locally). |
| **Android & iOS Native Bridges (`android/`, `ios/`)** | Hardware-accelerated front-camera capture and MediaPipe `FaceLandmarker` (`LIVE_STREAM`) inference on background threads, emitting compact 33-field numeric packets over `EventChannel`. | Android: Kotlin + CameraX `1.3.4` + `com.google.mediapipe:tasks-vision:0.10.21`. iOS: Swift `5.9` + AVFoundation + `MediaPipeTasksVision`. | **Implemented & Code-Audited** (Gradle/Xcode compilation and physical device validation **PENDING**). |
