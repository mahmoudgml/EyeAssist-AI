# EyeAssist — Phase 1 Handoff Guide (Eye-Gaze Tracking Engine & Flutter Plugin)

This document is the technical handoff package for integrating the **Phase 1 Eye-Gaze Tracking (`eye_assist_gaze`, schema v3)** component into the **EyeAssist Flutter Patient Mode** application.

- **Validation & Test Status:** See [PHASE1_VALIDATION_STATUS.md](PHASE1_VALIDATION_STATUS.md) for the exact verification status across Python, Dart, Android, and iOS.
- **Separation of Responsibilities:** This module owns front-camera gaze estimation, calibration, smoothing, blink/posture-drift safety, and normalized coordinate streaming. The Flutter Patient Mode team owns the virtual keyboard UI, key layout, key highlighting, dwell-time selection timers, sentence construction, and TTS playback.

---

## A. System Architecture & Signal Pipeline (Schema v3)

All camera capture and MediaPipe inference run **100% locally on the device** (offline, privacy-preserving). Raw camera images are processed in native memory and discarded immediately; only a compact 33-field numeric landmark/blendshape packet crosses the Flutter `EventChannel`.

### 1. MediaPipe Face Landmarker Extraction
Native Android (`CameraX` + `com.google.mediapipe:tasks-vision`) and iOS (`AVFoundation` + `MediaPipeTasksVision`) run `face_landmarker.task` (478 3D landmarks, 52 ARKit-compatible blendshapes, and 4×4 facial transformation matrix) on upright, horizontally mirrored front-camera frames:
- **Eye 1 (viewer-left / subject-right):** outer corner `33`, inner corner `133`, upper lid `159`, lower lid `145`, iris center `468`.
- **Eye 2 (viewer-right / subject-left):** inner corner `362`, outer corner `263`, upper lid `386`, lower lid `374`, iris center `473`.
- **Directional & blink blendshapes:** `eyeBlinkLeft/Right`, `eyeLookIn/Out/Up/Down` for both eyes.
- **Head pose:** Column-major (Android/iOS) and row-major (Python) 4×4 facial transformation matrices are decomposed identically into `(headYaw, headPitch, headRoll)` in radians.

### 2. Six Binocular Gaze Features (`FEATURE_DIM = 6`)
Each eye's iris center is projected onto its own **2D orthonormal eye-corner basis** $(\vec{u}_{\text{eye}}, \vec{v}_{\perp})$ normalized by eye corner width $w$. This makes raw eye ratios geometrically invariant to 2D head tilt (`roll`), X/Y camera translation, and camera distance (`zoom`), and avoids using raw eyelid coordinates in regression (so squinting is never mistaken for downward gaze).

Left and right eye signals are fused prior to regression using visibility/openness weights $q_i = w_i \cdot \max(0.20, 1 - \text{blink}_i)$ to eliminate left-vs-right multicollinearity:
1. `bino_u` — Binocular horizontal iris ratio along eye-corner axes.
2. `bino_v` — Binocular vertical iris offset perpendicular to eye-corner axes.
3. `bino_bs_h` — Binocular horizontal gaze blendshape differential.
4. `bino_bs_v` — Binocular vertical gaze blendshape differential.
5. `head_yaw` — Horizontal head turn angle (radians; jaw-coupled `head_pitch` is intentionally excluded so talking does not shift vertical gaze).
6. `upper_face_roll` — Jaw-free head tilt computed strictly from the outer eye corners (`33` → `263`).

### 3. Personalized Calibration & Differential Ridge Regression (`CalibrationProfile` v3)
- **Interleaved 9-point protocol:** Alternates center, top, bottom, left, and right targets so slow posture settling over time cannot correlate with screen `Y`. Head movement is **never** required during calibration (compatible with motor-impaired patients).
- **Per-target outlier filtering:** Rejects blink/closure frames and filters saccade outliers per target via Median Absolute Deviation (`2.5 × 1.4826 × MAD`).
- **Scale-floored standardization & differential Ridge penalties:**
  - Enforces physical minimum standard-deviation floors (`FEATURE_MIN_STD`, including `0.25 rad` on `head_yaw` and `upper_face_roll`) so stationary-head calibration never divides micro-drift by ~`0.001`.
  - Applies differential L2 penalties (`1.0×` primary axis eye terms, `4.0×` cross-axis eye terms, `12.0×` head terms, `1000.0×` blocking `head_yaw → Y` leakage) with Leave-One-Target-Group-Out cross-validation (`DEFAULT_LAMBDA_GRID = [0.1 .. 50.0]`) and unpenalized intercept.
  - Profiles carry explicit `version: 3`; loading incompatible v1/v2 profiles throws `FormatException` (Dart) / `ValueError` (Python) prompting recalibration.

### 4. Velocity-Adaptive One-Euro Filtering
- Defaults: `smoothingMinCutoff = 0.45 Hz`, `smoothingBeta = 0.35`, `smoothingDCutoff = 1.0 Hz`.
- Keeps stationary fixation steady (`0.45 Hz` cutoff when velocity ≈ 0) while opening bandwidth dynamically during fast intentional eye jumps (`beta = 0.35`).
- Includes `reanchor(x, y, timestampMs)` to seed post-blink recovery smoothly from the pre-blink anchor with zero velocity (preventing unfiltered `alpha = 1.0` spikes).

### 5. Confidence Estimation
Deterministic composite score in `[0.0, 1.0]` combining eye geometric visibility (`eye_width`), eye openness, inter-eye horizontal/vertical agreement, jaw-free posture proximity to the calibrated neutral envelope, and calibration CV error quality. Returns `0.0` immediately on face loss or eye occlusion.

### 6. Blink Freeze & Prompt Recovery
- **Entry:** Enters `TrackingState.blinking` immediately on static closure (`maxBlink >= 0.42` or `minAspect < 0.11`), rapid 1-frame blink onset (`Δblink >= 0.10` at `maxBlink >= 0.26`), or `>42%` relative eye-height drop (`minAspect < 0.58 × openAspectBaseline`). Rolls back and freezes `(x, y)` at `_preBlinkAnchor` (last clean frame with `maxBlink < 0.22`).
- **Exit & Recovery:** Exits `blinking` only after **2 consecutive frames spanning `>= 15 ms`** satisfy `minAspect >= 0.85 × openAspectBaseline`, `maxBlink < min(0.25, openBlinkBaseline + 0.08)`, and `|Δbino_v| <= 0.015` (with a 400 ms safety escape for intentional mild squinting), then re-anchors `OneEuroFilter2D`.

### 7. Jaw-Free Posture Drift Detection
- Tracks neutral upper-cranium geometry (`neutralFaceCenterX/Y`, `neutralInterOcular`, `neutralHeadYaw`, `neutralHeadRoll`) captured during calibration — **excluding jaw-sensitive `head_pitch`** so speaking aloud does not trigger false drift.
- Enters `TrackingState.postureDrift` immediately on severe shifts (`driftRatio >= 1.6`) or after `1500 ms` sustained outside the calibrated zone (`driftRatio >= 1.0`, i.e., `>14%` frame shift, `>28%` distance scale change, or `>0.35 rad` rotation).
- Caps `confidence <= 0.25`, blocks selection (`state.isSafeForSelection == false`), exposes a human-readable `tracker.lastDriftReason`, and **auto-recovers** to `tracking` when the user returns within `driftRatio < 0.85`.

### 8. Face-Loss & Occlusion Recovery
- On `noFaceDetected` or `lowLightOrOccluded` (`minEyeWidth < 0.012`), resets `OneEuroFilter2D`, emits `confidence = 0.0`, and arms a **3-frame re-entry settling gate** (`reentrySettleFrames = 3`) so clipped camera-border landmarks as a user returns into view cannot spike the cursor.

---

## B. Flutter Integration Contract

### 1. Public Output Data Structure (`GazePoint`)
```dart
class GazePoint {
  final double x;          // Normalized [0.0 .. 1.0] (0.0 = left edge, 1.0 = right edge)
  final double y;          // Normalized [0.0 .. 1.0] (0.0 = top edge, 1.0 = bottom edge)
  final double confidence; // Reliability score [0.0 .. 1.0]
  final int timestamp;     // Unix epoch milliseconds
  final TrackingState state;

  Map<String, dynamic> toJson(); // Exact contract: {"x", "y", "confidence", "timestamp"}
}
```

**Screen Mapping in Flutter Widgets:**
```dart
// Map normalized [0..1] coordinates to logical Flutter viewport pixels (LayoutBuilder / MediaQuery):
final double logicalX = gaze.x * viewportSize.width;
final double logicalY = gaze.y * viewportSize.height;
```

### 2. Tracking States & Virtual Keyboard Dwell-Selection Safety Rules

| `TrackingState` | `isSafeForSelection` | Typical `confidence` | Virtual Keyboard Dwell-Timer Behavior |
| :--- | :---: | :---: | :--- |
| `tracking` | **`true`** | `0.60 – 0.95` | **Advance dwell timer** when `gaze.confidence >= 0.60` inside key bounds. |
| `blinking` | `false` | `0.25` (`<=350ms`) / `0.05` | **Pause (hold, do NOT reset)** active dwell timer during brief natural blinks (`<= 350 ms`); never trigger selection while blinking. |
| `postureDrift` | `false` | `<= 0.25` | **Block selection & pause/cancel dwell.** Display `tracker.lastDriftReason` banner with a "Recalibrate" caregiver action. |
| `noFaceDetected` | `false` | `0.00` | **Cancel active dwell timer**; show subtle "Face not visible" indicator. |
| `lowLightOrOccluded` | `false` | `0.00 – 0.20` | **Pause/cancel dwell timer** (includes brief 2-frame re-entry settle). |
| `uncalibrated` | `false` | `<= 0.40` | Prompt user/caregiver to complete calibration before keyboard typing. |
| `uninitialized` / `error` | `false` | `0.00` | Show camera/model setup error state. |

**Mandatory Dwell Selection Guard:**
```dart
final bool canAdvanceDwell =
    gaze.state.isSafeForSelection && gaze.confidence >= 0.60;
```

### 3. Camera Lifecycle, Calibration & Resource Disposal
```dart
// 1. Instantiate (use MockEyeGazeTracker() on emulators/UI tests)
final EyeGazeTracker tracker = useMock
    ? MockEyeGazeTracker()
    : MediaPipeEyeGazeTracker();

// 2. Initialize & Start (after runtime camera permission is granted)
await tracker.initialize(const GazeTrackerConfig(targetFps: 30));
await tracker.start();

// 3. Interleaved 9-Point Calibration (Flutter renders dots; plugin handles sampling & Ridge fit)
await tracker.beginCalibration();
const interleavedTargets = <Offset>[
  Offset(0.50, 0.50), Offset(0.10, 0.12), Offset(0.90, 0.88),
  Offset(0.90, 0.12), Offset(0.10, 0.88), Offset(0.50, 0.12),
  Offset(0.50, 0.88), Offset(0.10, 0.50), Offset(0.90, 0.50),
];
for (final pt in interleavedTargets) {
  showCalibrationDot(pt);
  await tracker.captureCalibrationPoint(targetX: pt.dx, targetY: pt.dy);
}
final CalibrationReport report = await tracker.completeCalibration();

// 4. Optional Local Persistence (catches FormatException if schema version changes)
final String? savedJson = tracker.exportCalibrationProfile();
if (savedJson != null) {
  try {
    await tracker.importCalibrationProfile(savedJson);
  } on FormatException {
    // Incompatible profile version -> run fresh calibration
  }
}

// 5. App Lifecycle & Disposal (WidgetsBindingObserver)
// paused / inactive -> await tracker.pause();
// resumed           -> await tracker.resume();
// dispose           -> await tracker.dispose();
```

### 4. Native Asset & Platform Setup Checklist
- **Model file (`face_landmarker.task`, ~3.8 MB):**
  - Android: `android/app/src/main/assets/face_landmarker.task`
  - iOS: Add `face_landmarker.task` to Xcode `Runner` target resources.
- **Android:** `minSdkVersion 24`, `compileSdk 34`, `<uses-permission android:name="android.permission.CAMERA" />`, `MainActivity` implementing `LifecycleOwner` (`FlutterActivity` / `FlutterFragmentActivity`).
- **iOS:** `platform :ios, '13.0'`, `NSCameraUsageDescription` in `Info.plist`, `pod install`.

---

## C. Verified Desktop Webcam Benchmark (Runs #4 & #5)

> [!IMPORTANT]
> The metrics below were measured on a **Windows 11 laptop (`1920×1080` display, `640×480` built-in RGB webcam @ 30 FPS)** using the validated Python v3 engine across 12 unseen interior targets (`x ∈ [0.20, 0.80]`, `y ∈ [0.22, 0.78]`) immediately following a fresh 9-point calibration (`900 ms` settle window, live cursor hidden during sampling).
> **Two-run averages are descriptive summaries of these two sessions only — not statistical guarantees or mobile-device performance claims.**

| Metric | Run #4 (Session A) | Run #5 (Session B) | Descriptive Two-Run Average *(Not a Statistical Guarantee)* |
| :--- | :---: | :---: | :---: |
| **Calibration Valid Samples / CV Error** | `248` / `0.0870` | `248` / `0.1233` | `248` / `0.1052` |
| **Normalized Mean Error** | `0.1007` (10.07%) | `0.0922` (9.22%) | `0.0964` (9.64%) |
| **Normalized Median Error** | `0.0925` (9.25%) | `0.0710` (7.10%) | `0.0817` (8.17%) |
| **Normalized P95 Error** | `0.1929` (19.29%) | `0.1848` (18.48%) | `0.1888` (18.88%) |
| **Horizontal Mean Error (`meanX`)** | `0.0443` (4.43%) | `0.0322` (3.22%) | `0.0383` (3.83%) |
| **Vertical Mean Error (`meanY`)** | `0.0871` (8.71%) | `0.0812` (8.12%) | `0.0841` (8.41%) |
| **Pixel Mean / Median / P95 (`1920×1080`)** | `131.8 / 121.0 / 223.4 px` | `116.6 / 111.8 / 211.1 px` | `124.2 / 116.4 / 217.3 px` |
| **Stationary Fixation Jitter (Norm / `1080p`)** | `0.0216` / `27.43 px` | `0.0130` / `15.45 px` | `0.0173` / `21.44 px` |
| **Sustained FPS** | `29.99 FPS` | `29.98 FPS` | `29.99 FPS` |
| **Mean / P95 Latency** | `28.17 / 54.08 ms` | `28.42 / 56.21 ms` | `28.30 / 55.15 ms` |

---

## D. Known Limitations & Virtual Keyboard Design Guidance

1. **Limited sample scope:** Real-world validation currently covers **two reproducibility sessions** on a single desktop webcam and user, evaluated across **12 unseen interior point targets** per session.
2. **Point-target proximity ≠ virtual keyboard accuracy:** Diagnostic radial point-target hit-rate (in `evaluation_metrics.dart` / `example/lib/main.dart`) checks geometric proximity to isolated dots only. **Actual virtual keyboard selection accuracy has not yet been measured** and depends on rectangular key boundaries, inter-key padding, dwell duration (e.g., `600–1000 ms`), and visual dwell feedback.
3. **Flutter & native mobile bridges are not yet device-tested:** `flutter analyze`, `flutter test`, Android CameraX/MediaPipe execution, and iOS AVFoundation/CocoaPods compilation were **blocked** in the AI development environment (no Flutter/Android/Xcode SDKs installed) and **must be verified on physical Android and iOS devices** before clinical/patient testing (see [PHASE1_VALIDATION_STATUS.md](PHASE1_VALIDATION_STATUS.md)).
4. **Hardware, lighting, and user variability:** Gaze accuracy and frame rate will vary across front-camera sensor resolutions/FOVs, portrait vs. landscape mounting angles, eyeglasses glare, room lighting, and individual eye anatomy.
5. **Recommended keyboard layout sizing:** Because vertical RGB gaze error (`~8.1–8.7%`) is roughly twice horizontal error (`~3.2–4.4%`), avoid dense 10-column mobile QWERTY layouts; prefer **spacious 4×3, 5×3, or 5×4 button grids** (especially taller rows) paired with Phase 2 AI word prediction.
