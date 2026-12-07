# Project Overview — Problem, Goals & System Role

## 1. The Problem Gaze Tracking Solves in EyeAssist

**EyeAssist** is an assistive communication system designed for people with severe motor disabilities (such as amyotrophic lateral sclerosis / ALS, tetraplegia, cerebral palsy, or brainstem stroke) who cannot reliably use touchscreens, physical keyboards, mice, or speech to communicate.

For many users in this population, voluntary **eye movement** remains one of the most reliable controllable motor channels. However, dedicated commercial eye-tracking hardware (infrared eye trackers and AAC communication tablets) is often expensive, specialized, and inaccessible in everyday settings.

The **Phase 1 Gaze Tracking subsystem** addresses this gap by estimating where the user is looking on a screen using **only a standard front-facing RGB camera** (on a smartphone, tablet, or laptop)—with no infrared sensors, no wearable hardware, and no cloud streaming.

---

## 2. Why Eye-Gaze Interaction Matters for Target Users

- **Zero physical touch required:** Users can move a cursor across communication buttons or keyboard zones using eye movement alone.
- **Stationary-head friendly:** Motor-impaired patients often cannot turn or nod their heads smoothly. The EyeAssist v3 calibration and feature design explicitly supports **stationary-head calibration** without requiring deliberate head sweeps.
- **Natural human behavior tolerated:** Patients blink frequently, speak or move their jaw, experience slow seated posture settling, or briefly have someone pass in front of the camera. The subsystem must tolerate these events safely rather than firing accidental key selections.
- **Accessible hardware:** Targeting standard RGB front cameras keeps the system compatible with commodity Android and iOS devices as well as standard laptops during prototyping.

---

## 3. Subsystem Inputs and Outputs

### Inputs
- **Live front-camera RGB video frames** (`640×480`, horizontally mirrored so viewer-left matches `x = 0.0` and viewer-right matches `x = 1.0`).
- **Per-patient calibration samples** collected while the host UI displays known normalized targets (interleaved 9-point default or 5-point quick grid).
- **Runtime configuration** (`GazeTrackerConfig`) with validated v3 defaults for FPS, One-Euro smoothing, blink onset/recovery, face re-entry settling, and posture-drift bounds.

### Outputs
1. **Continuous `Stream<GazePoint>`** (Dart) / `GazePoint` (Python):
   - `x` (`double`, `[0.0, 1.0]`): Normalized horizontal screen coordinate (`0.0` = left edge, `1.0` = right edge).
   - `y` (`double`, `[0.0, 1.0]`): Normalized vertical screen coordinate (`0.0` = top edge, `1.0` = bottom edge).
   - `confidence` (`double`, `[0.0, 1.0]`): Deterministic reliability score.
   - `timestamp` (`int`): Unix epoch timestamp in milliseconds.
   - `state` (`TrackingState`): Operational health status (`tracking`, `blinking`, `posture_drift`, `no_face_detected`, `low_light_or_occluded`, `uncalibrated`, `uninitialized`, `error`).
   - Exact serialized JSON contract (`GazePoint.toJson()` / `to_json_dict()`):
     ```json
     {"x": 0.65, "y": 0.32, "confidence": 0.91, "timestamp": 1765000000}
     ```
2. **State transition stream (`Stream<TrackingState>`)** and human-readable drift reason (`lastDriftReason`) for caregiver/patient UI feedback.
3. **Calibration quality report (`CalibrationReport`)** and serializable schema-v3 calibration profile JSON (`exportCalibrationProfile()` / `importCalibrationProfile()`).

---

## 4. Role Inside EyeAssist Patient Mode & Communication With Flutter

EyeAssist separates responsibilities strictly across modular boundaries:

```mermaid
flowchart LR
    CAM["Front RGB Camera\n(Device Hardware)"]
    subgraph Phase1["Phase 1: Eye-Gaze Tracking Plugin (eye_assist_gaze)"]
        NAT["Native Android (Kotlin) /\niOS (Swift) + MediaPipe\nFace Landmarker"]
        ENG["Shared Dart v3 Engine\n6 Binocular Features -> Ridge ->\nOne-Euro -> Blink/Drift/Confidence"]
        NAT -->|"EventChannel:\n33-field numeric packet"| ENG
    end

    subgraph FlutterUI["Flutter Patient Mode App (Owned by Flutter Dev)"]
        CALUI["Calibration Screen\n(Draws 9-pt targets)"]
        KB["Virtual Keyboard &\nDwell-Time Engine"]
        SENT["Sentence Builder &\nCaregiver Banners"]
    end

    subgraph LaterPhases["Future AI Phases (Out of Phase 1 Scope)"]
        P2["Phase 2: AI Word Prediction"]
        P3["Phase 3: Text-to-Speech (TTS)"]
    end

    CAM --> NAT
    ENG -->|"Stream&lt;GazePoint&gt; + Stream&lt;TrackingState&gt;"| KB
    ENG -.->|"lastDriftReason / stateStream"| SENT
    CALUI <-->|"beginCalibration / captureCalibrationPoint / completeCalibration"| ENG
    KB --> SENT
    SENT -.-> P2
    SENT -.-> P3
```

### How It Communicates With Flutter
- **Platform Channels (internal to the plugin):**
  - `MethodChannel('com.eyeassist.gaze/methods')`: Control commands (`initialize`, `start`, `pause`, `resume`, `stop`, `dispose`).
  - `EventChannel('com.eyeassist.gaze/features')`: Streams only a compact **33-field numeric map** (`RawFaceFeatures`) per frame from native memory to Dart. Raw RGB images **never** cross the Flutter bridge.
- **Public Dart Interface (`EyeGazeTracker`):** The Flutter application never sees camera buffers, MediaPipe landmarks, or Ridge matrices. It interacts exclusively with `EyeGazeTracker` (`MediaPipeEyeGazeTracker` on devices or `MockEyeGazeTracker` on emulators).

---

## 5. Why the Pipeline Runs 100% Locally / On-Device

Running gaze tracking locally instead of streaming camera frames to a remote backend API is an architectural requirement for four concrete reasons:

1. **Patient Privacy & Biometric Safety:** Front-camera video continuously captures a vulnerable user's face in home or clinical environments. Local execution guarantees that **no facial image or video frame is ever stored on disk or transmitted over a network**.
2. **Real-Time Latency & Responsiveness:** Interactive gaze cursor control requires ~`20–30 FPS` with low frame-to-frame latency (`~28 ms` mean measured on desktop CPU in Runs #4 and #5). Network round-trip latency, jitter, and frame encoding/decoding overhead would degrade cursor responsiveness and break smooth One-Euro filtering.
3. **Offline Reliability:** Assistive communication must work without Wi-Fi or cellular connectivity (e.g., hospitals, transport, or home outages).
4. **Bandwidth & Cost:** Streaming `640×480` RGB video at `30 FPS` continuously for hours per day would consume excessive battery, mobile data, and server compute costs.

---

## 6. Gaze Estimation vs. Actual Keyboard Selection

A critical conceptual boundary—especially during academic evaluation and defense—is the difference between **gaze estimation** and **virtual keyboard selection**:

| Dimension | Gaze Estimation (Phase 1 Scope) | Virtual Keyboard Selection (Flutter UI Integration) |
| :--- | :--- | :--- |
| **Output** | Continuous normalized screen coordinate `(x, y)` + `confidence` + `TrackingState`. | Discrete key/button activation (e.g., pressing letter `"A"` or a predicted word). |
| **Primary Metrics** | Normalized Euclidean error (`mean`, `median`, `P95`), axis errors (`meanX`, `meanY`), pixel error, stationary fixation jitter, FPS, latency. | Key selection hit rate, false-selection rate, words/characters per minute (WPM/CPM), blink/drift false-trigger count. |
| **Depends On** | Camera optics, lighting, MediaPipe landmarks, feature invariance, calibration quality, smoothing. | **All of the above PLUS** rectangular key dimensions, inter-key padding, layout density (e.g., 4×3 vs. 10-column QWERTY), dwell duration (`600–1000 ms`), visual feedback, and dwell pause/reset rules. |
| **Current Validation Status** | **Measured on desktop webcam** (Runs #4 & #5: `9.2–10.1%` mean normalized error, `15–27 px` jitter at `1080p`). **Pending on mobile.** | **Not yet measured.** Diagnostic radial proximity (`diagnosticHitRadiusNorm`) in `evaluation_metrics.dart` checks distance to isolated dots only and is **not** keyboard selection accuracy. |

> [!NOTE]
> Because vertical RGB gaze error (`~8.1–8.7%` in Runs #4–#5) is roughly twice horizontal error (`~3.2–4.4%`), Phase 1's empirical results directly inform Phase 2 / Flutter UI design: spacious grid layouts (such as 4×3, 5×3, or 5×4 tiles with taller rows) paired with AI word prediction are far more realistic than dense 10-column mobile QWERTY keyboards.
