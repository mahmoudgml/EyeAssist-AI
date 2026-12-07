# Failure Handling & Tracking States

Assistive eye-gaze communication must fail **safely**: a momentary blink, caregiver walking across the camera, dim lighting, or slumped posture should **never** trigger accidental key selections. This document specifies the exact state machine implemented in [engine.py](../../python_prototype/eye_assist_gaze/engine.py), [gaze_engine.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/gaze_engine.dart), and [mediapipe_eye_gaze_tracker.dart](../../flutter_plugin/eye_assist_gaze/lib/src/mediapipe_eye_gaze_tracker.dart).

---

## 1. State Transition Diagram (Implemented Logic)

```mermaid
stateDiagram-v2
    [*] --> uninitialized
    uninitialized --> uncalibrated: initialize() [no profile]
    uninitialized --> tracking: initialize() [profile loaded]

    uncalibrated --> tracking: completeCalibration() / importCalibrationProfile()
    uncalibrated --> blinking: blink onset / closure
    uncalibrated --> no_face_detected: !faceDetected
    uncalibrated --> low_light_or_occluded: minEyeWidth < 0.012

    tracking --> blinking: maxBlink >= 0.42 OR minAspect < 0.11\nOR onset delta >= 0.10 at >= 0.26\nOR aspect < 0.58 * baseline
    blinking --> tracking: cleared (2 frames & >=15ms)\n[reanchor OneEuroFilter2D]
    blinking --> uncalibrated: cleared [if uncalibrated]

    tracking --> posture_drift: driftRatio >= 1.6 (immediate)\nOR driftRatio >= 1.0 for >= 1500ms
    posture_drift --> tracking: driftRatio < 0.85 (auto-recover)
    posture_drift --> blinking: blink detected
    posture_drift --> no_face_detected: !faceDetected

    tracking --> no_face_detected: !faceDetected\n[reset filter, arm 3-frame settle]
    tracking --> low_light_or_occluded: minEyeWidth < 0.012\n[reset filter, arm 3-frame settle]
    blinking --> no_face_detected: !faceDetected
    blinking --> low_light_or_occluded: minEyeWidth < 0.012

    no_face_detected --> low_light_or_occluded: face returns (re-entry frames 1-2)\n[conf = 0.20, hold last (x, y)]
    low_light_or_occluded --> tracking: 3rd valid re-entry frame [calibrated]
    low_light_or_occluded --> uncalibrated: 3rd valid re-entry frame [uncalibrated]

    tracking --> error: MethodChannel / EventChannel error
    uncalibrated --> error: MethodChannel / EventChannel error
```

---

## 2. Complete Behavioral Matrix by Operational Condition

| Condition / `TrackingState` (`wireValue`) | Exact Trigger in Code | Gaze Coordinates `(x, y)` | `confidence` | `isSafeForSelection` | Recovery Mechanism |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Uninitialized** (`uninitialized`) | Initial tracker state before `initialize()` | None emitted yet | — | `false` | Call `tracker.initialize()`. |
| **Uncalibrated** (`uncalibrated`) | Active face/eyes detected, but `_profile == null` | Heuristic fallback (`x = clamp(bino_u)`, `y = clamp(0.5 + 2.5 * bino_v)`) smoothed via One-Euro | `<= 0.40` (`0.4 * vis * open * cons`) | `false` | Complete calibration (`completeCalibration()`) or load a v3 profile (`importCalibrationProfile()`). |
| **Normal Tracking** (`tracking`) | Calibrated v3 profile active, face visible, `minEyeWidth >= 0.012`, not blinking, re-entry settled, not in posture drift | Calibrated Ridge prediction clamped to `[0, 1]`, smoothed by `OneEuroFilter2D(0.45, 0.35)` | Composite `[0.0, 1.0]` (typically `0.60–0.95`) | **`true`** *(dwell guard still requires `confidence >= 0.60`)* | Continuous normal operation; updates rolling open-eye baselines & `_preBlinkAnchor` when `maxBlink < 0.22`. |
| **Low Confidence During Tracking** (`tracking` with `conf < 0.60`) | Valid tracking state, but degraded eye visibility, partial squint, eye disagreement, mild drift (`0.35 < driftRatio < 1.0`), or high CV error lowers composite score | Continues updating filtered `(x, y)` | `< 0.60` | `true` on enum, **blocked by host dwell guard** (`conf >= 0.60`) | Returns above `0.60` automatically as lighting, eye openness, or posture improves. |
| **Blinking** (`blinking`) | Static closure (`maxBlink >= 0.42` or `minAspect < 0.11`), OR rapid onset (`Δblink >= 0.10` & `maxBlink >= 0.26`), OR relative lid drop (`minAspect < 0.58 * baseline`) | **Rolled back & frozen** at `_preBlinkAnchor` (last clean frame with `maxBlink < 0.22`) | `0.25` while `heldMs <= 350 ms`; drops to `0.05` if eyes stay closed `> 350 ms` | `false` | Exits only after `2` consecutive frames spanning `>= 15 ms` pass `is_blink_cleared` (`maxBlink < min(0.25, base+0.08)`, `minAspect >= max(0.11, 0.85*base)`, `|Δbino_v| <= 0.015`, not re-closing), or after `400 ms` mild-squint safety escape (`aspect >= 0.70*base`), then calls `OneEuroFilter2D.reanchor()`. |
| **Face Loss** (`no_face_detected`) | `!raw.faceDetected` (MediaPipe detected 0 faces or `< 478` landmarks) | Holds `_lastValidX, _lastValidY`; resets filter, clears blink & drift timers, arms 3-frame re-entry settle | `0.0` | `false` | When face returns, passes through 2 re-entry settle frames (`low_light_or_occluded`, `conf = 0.20`), resets filter cleanly on frame 3, and resumes `tracking` (or `uncalibrated`). |
| **Low Light / Occlusion / Re-Entry Settle** (`low_light_or_occluded`) | Either (a) `min(eye1Width, eye2Width) < 0.012` (too far/occluded/bad lighting) OR (b) frames 1–2 of face re-entry (`_needsReentrySettle`) | Holds `_lastValidX, _lastValidY` | `0.0` (occlusion) or `0.20` (re-entry frames 1–2) | `false` | Clears automatically on the 3rd consecutive valid open-eye frame (`reentry_settle_frames = 3`), resetting One-Euro cleanly before emitting `tracking`. |
| **Posture Drift** (`posture_drift`) | Jaw-free upper-cranium `driftRatio >= 1.6` (immediate) OR `driftRatio >= 1.0` sustained for `>= 1500 ms` (`>14%` X/Y shift, `>28%` IOD distance change, or `>0.35 rad` yaw/roll) | Continues computing filtered `(x, y)` (so user can see cursor status) | **Capped at `min(conf, 0.25)`** | `false` | Auto-recovers to `tracking` when `driftRatio < 0.85`, OR caregiver triggers recalibration. `lastDriftReason` explains which axis drifted. |
| **Runtime Error** (`error`) | `MethodChannel` exception on `start()` or `EventChannel` `onError` (`CAMERA_START_FAILED`, `CAMERA_UNAVAILABLE`, `CAMERA_OUTPUT_ERROR`, `MEDIAPIPE_ERROR`, `FRAME_PROCESSING_ERROR`) | No `GazePoint` emitted for the error event | — | `false` | Host app catches `PlatformException` / listens to `stateStream == TrackingState.error`, displays error UI, and retries `initialize()`/`start()` or switches to `MockEyeGazeTracker`. |

---

## 3. Recommended Virtual Keyboard Dwell-Timer Actions

| State / Condition | Virtual Keyboard Dwell-Timer Behavior | UI Feedback |
| :--- | :--- | :--- |
| `tracking` & `confidence >= 0.60` | **Advance dwell timer** while `(x, y)` stays inside a key's bounds | Highlight active key + fill dwell progress ring |
| `blinking` (brief, `conf == 0.25`) | **Pause / hold** dwell progress (do **not** reset immediately) | Optional subtle amber cursor ring |
| `blinking` (prolonged, `conf == 0.05`) | **Cancel / reset** dwell progress | Eyes-closed indicator |
| `posture_drift` | **Block selection & cancel dwell** | Show caregiver banner with `tracker.lastDriftReason` + "Recalibrate" button |
| `no_face_detected` / `low_light_or_occluded` | **Pause or cancel dwell** (never fire selection) | Subtle "Face not visible / check lighting" status badge |
| `uncalibrated` / `uninitialized` / `error` | **Disable keyboard typing** | Prompt calibration or camera setup |

---

## 4. Verification Status of Failure Modes

- **Verified via automated Python `pytest` suite (`36/36` passing):** Face loss, 3-frame re-entry transient suppression, `POSTURE_DRIFT` entry/cap/auto-recovery, jaw-pitch talking invariance, 2D head-roll invariance, squint invariance, synthetic blink lifecycle, pre-onset rollback, lagging-blendshape aspect drop, mild-squint escape, and **replay of all 4 real webcam blinks in `blink_trace.csv`**.
- **Verified qualitatively on live Windows 11 webcam (Runs #2–#5):** Blinking without downward jump, talking without recalibration, covering camera / walking away and returning, and leaning outside posture zone + returning.
- **Code-audited only (pending Flutter SDK & physical mobile devices):** Dart state machine execution (`flutter test`), Android `EventChannel`/`MethodChannel` runtime error paths, and iOS `AVCaptureSession` interruption/error handling.
