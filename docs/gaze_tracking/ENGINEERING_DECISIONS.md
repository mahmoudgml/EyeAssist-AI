# Engineering Decisions — Architectural Decision Record (ADR)

This document records **why** every major architectural and algorithmic choice in the EyeAssist Gaze Tracking subsystem was made, what alternatives were evaluated, what trade-offs exist, and what evidence supports each decision.

> [!NOTE]
> **Evidence Discipline:** Only alternatives explicitly evaluated in the approved Phase 1 investigation plan or empirically tested during Runs #1–#5 are cited as evidence. Where an alternative was evaluated conceptually/architecturally rather than experimentally benchmarked, that is stated explicitly.

---

## Decision 1 — MediaPipe Face Landmarker as Landmark Provider

- **Decision:** Use Google's on-device **MediaPipe Tasks Vision (`FaceLandmarker`, `face_landmarker.task`, ~3.8 MB)** natively on Android (`tasks-vision:0.10.21`), iOS (`MediaPipeTasksVision`), and desktop Python (`mediapipe`).
- **Alternatives Considered (architectural comparison, not experimentally benchmarked):**
  1. *WebGazer.js inside Flutter WebView:* Rejected due to GPL-3.0 licensing, PlatformView/WebView performance overhead, and OS suspension of JavaScript/camera streams when a WebView sits behind Flutter's full-screen keyboard.
  2. *Apple ARKit (`ARFaceAnchor.lookAtPoint`):* Rejected as sole backend because it is iOS-only and requires TrueDepth IR hardware, excluding all Android devices and older/SE iPhones/iPads.
  3. *Google ML Kit Face Mesh / Face Detection:* Excluded because ML Kit Face Mesh is Android-only and standard ML Kit Face Detection provides no iris landmarks.
  4. *Commercial SDKs (e.g., Eyedid / SeeSo):* Rejected due to proprietary commercial licensing, startup internet license-check requirement (violating 100% offline privacy), and black-box internals limiting academic AI ownership.
  5. *Appearance-based deep CNNs (L2CS-Net / AFF-Net / iTracker via TFLite/ONNX):* Rejected for Phase 1 due to chained multi-model mobile compute load (face detector + eye CNN), non-commercial/research-only pretrained weight licenses, and the fact that they still require per-user screen calibration.
- **Why Appropriate:** Single lightweight Apache-2.0 model providing 478 3D landmarks (including 10 iris points), 52 ARKit-compatible blendshapes, and a 4×4 head-pose matrix across Android, iOS, and Python, 100% offline.
- **Trade-offs:** Standard RGB landmark precision (especially vertically under eyelid occlusion) is lower than dedicated infrared/TrueDepth trackers.
- **Evidence:** Sustained `29.98–29.99 FPS` and `28.17–28.42 ms` mean CPU latency on Windows 11 desktop webcam (Runs #4–#5). Mobile FPS/latency remains **pending physical Android/iOS testing**.

---

## Decision 2 — Custom Gaze Estimation Pipeline Over Off-the-Shelf Black-Box SDK

- **Decision:** Build a custom, transparent gaze estimation pipeline (binocular feature engineering, MAD outlier rejection, differential Ridge calibration, One-Euro smoothing, blink freeze/reanchor, jaw-free posture drift, confidence scoring) on top of MediaPipe landmarks.
- **Alternatives Considered:** Turnkey commercial gaze SDKs or raw MediaPipe gaze blendshapes alone.
- **Why Appropriate:** MediaPipe does not output calibrated screen coordinates, blink-free cursor anchors, or posture-drift safety gates. Owning the pipeline enabled empirical root-cause debugging (e.g., fixing Run #1 head-position overfitting, Run #2 left/right collinearity jitter, and Run #3 post-blink downward jumps) and gives full scientific ownership for a graduation project.
- **Trade-offs:** Requires engineering and maintaining mathematical parity across Python and Dart.
- **Evidence:** Direct experimental progression from Run #1 (`0.4779` mean normalized error) to Run #4 (`0.1007`) and Run #5 (`0.0922`), plus zero post-blink spikes on `blink_trace.csv`.

---

## Decision 3 — Calibrated Regression Instead of Training a Deep Learning Model From Scratch

- **Decision:** Combine MediaPipe's pre-trained deep facial landmark network with a lightweight per-user regularized linear regression model rather than training an end-to-end gaze CNN from scratch.
- **Alternatives Considered:** Training or fine-tuning a deep appearance-based gaze CNN (e.g., GazeCapture / MPIIGaze / L2CS-Net architectures).
- **Why Appropriate:**
  1. Training an end-to-end gaze CNN that generalizes across unseen cameras, users, lighting, and phone geometries requires hundreds of thousands of labeled gaze images across many subjects—infeasible and unnecessary when MediaPipe already solves the deep vision problem (iris + face mesh).
  2. Even published deep gaze CNNs still require **per-user calibration** to map 3D gaze rays onto an arbitrary smartphone/laptop screen geometry.
  3. A 6-feature linear Ridge model fits in **milliseconds on-device** using only ~240 frames from a 12-second 9-point calibration—something a deep neural network cannot train reliably without massive overfitting.
- **Trade-offs:** Cannot exploit raw eye-image pixel appearance cues beyond MediaPipe's landmarks and blendshapes (e.g., corneal reflections or subtle sclera shading).
- **Evidence:** Fits reliably from `248` valid frames in Runs #4 and #5, running real-time on CPU (`~28 ms/frame`, dominated by MediaPipe inference; Ridge dot product takes microseconds).

---

## Decision 4 — Ridge Regression (L2-Regularized Linear Model) With Differential Penalties

- **Decision:** Use L2-regularized linear Ridge Regression with an unpenalized intercept, physical minimum standard-deviation floors (`FEATURE_MIN_STD`), axis-specific differential penalties (`PENALTY_MULTIPLIERS_X/Y`), and Leave-One-Target-Group-Out CV over 8 $\lambda$ candidates.
- **Alternatives Considered:**
  - *Ordinary Least Squares (OLS):* Unstable when features are noisy or nearly constant (stationary head), causing severe weight explosion.
  - *Degree-2 polynomial / nonlinear regression:* Briefly considered as an optional extension in the initial plan, but **not adopted** because with only 9 distinct calibration targets, quadratic terms dramatically increase overfitting risk—especially on the noisy vertical axis.
  - *Isotropic Ridge ($\lambda I$):* Used in Run #1 (v1), where it still allowed cross-axis leakage and stationary-head drift overfitting (`13.8×` slope on `face_center_y` and `9.0×` slope on `head_pitch`).
- **Why Appropriate:** Closed-form `7×7` linear system solves identically in Python (`np.linalg.solve`) and pure Dart (`matrix_math.dart`, ~65 LOC, zero third-party math packages), generalizes smoothly to unseen targets, and explicitly blocks `head_yaw → Y` leakage via `1000×` penalty.
- **Trade-offs:** Assumes an approximately affine mapping between normalized eye features and screen coordinates within the calibrated posture envelope.
- **Evidence:** Run #1 → Run #2 dropped unseen normalized error from `0.4779` to `0.1692` (`-64.6%`); Run #4 & Run #5 achieved `0.1007` and `0.0922` with stable fitted gains (`+0.328` X gain in both runs; `+0.301` vs `+0.290` Y gain).

---

## Decision 5 — Mandatory Per-User Calibration

- **Decision:** Require an explicit interleaved 9-point (or quick 5-point) user calibration before enabling `TrackingState.tracking` / `isSafeForSelection == true`.
- **Alternatives Considered:** Calibration-free heuristic mapping (present only as `TrackingState.uncalibrated` fallback with `confidence <= 0.40`).
- **Why Appropriate:** Without calibration, the system does not know the physical screen size, camera offset relative to screen center, user viewing distance, or individual anatomical eye-socket ratios (angle kappa / eyelid geometry).
- **Trade-offs:** Adds ~12–15 seconds of setup per new seating/mounting position (mitigated by local JSON profile export/import when device mount is fixed).
- **Evidence:** Uncalibrated fallback simply clamps raw `bino_u` and `0.5 + 2.5 * bino_v`, which cannot match screen edges; Runs #4–#5 show fresh calibration yields `~3.2–4.4%` horizontal and `~8.1–8.7%` vertical unseen error.

---

## Decision 6 — Six Binocular-Fused Features (`v3`) Over Separate Left/Right Features (`v1`/`v2`)

- **Decision:** Fuse left and right eye iris ratios and blendshapes prior to regression using visibility/openness weights $q_i = w_i \cdot \max(0.20, 1 - \text{blink}_i)$, reducing the feature vector from 18 (`v1`) → 14 (`v2`) → **6 (`v3`)**.
- **Alternatives Considered:** Keeping individual left-eye, right-eye, and mean features together (tested empirically in Run #1 and Run #2).
- **Why Appropriate:** Both eyes move conjugately (together). Keeping `eye1_v`, `eye2_v`, and `mean_v` simultaneously in Run #2 caused multicollinearity: Ridge assigned `-7.61` to one eye and `+17.03` to the other, cancelling signal while **multiplying uncorrelated per-eye MediaPipe landmark noise by `2.8×`**. Pre-fusing into `bino_u, bino_v, bino_bs_h, bino_bs_v` makes opposite-sign weight cancellation mathematically impossible and averages out independent per-eye jitter.
- **Trade-offs:** Slightly less able to compensate if one eye has a persistent systematic landmark offset relative to the other (monocular asymmetry), though visibility weighting favors the clearer eye during partial occlusion.
- **Evidence:** Confirmed in synthetic noise tests (`test_binocular_fusion_reduces_independent_per_eye_jitter`), Run #2 → Run #3 calibration CV drop (`0.1117` → `0.0809`), and Runs #4–#5 stationary jitter (`15.45–27.43 px` at `1080p`).

---

## Decision 7 & 8 — Adaptive Filtering Using the One-Euro Filter (`minCutoff=0.45, beta=0.35`)

- **Decision:** Smooth predicted coordinates using a 2D **One-Euro Filter** (`minCutoff = 0.45 Hz`, `beta = 0.35`, `dCutoff = 1.0 Hz`).
- **Alternatives Considered:**
  - *No filtering:* Raw frame-to-frame iris noise makes dwell fixation jitter across adjacent buttons.
  - *Simple moving average / fixed exponential low-pass filter:* Forces a permanent trade-off—low cutoff eliminates jitter but lags badly when moving between keys; high cutoff is responsive but leaves high dwell jitter.
  - *Kalman filter:* *(Reasoning reconstructed from implementation)* Requires tuning process/measurement noise covariance matrices and motion dynamics models, whereas eye movements alternate abruptly between near-zero-velocity fixations and high-velocity ballistic saccades—a regime specifically addressed by the speed-adaptive One-Euro filter with just two intuitive parameters.
- **Why Appropriate:** Low `minCutoff = 0.45 Hz` keeps the cursor steady during dwell (`15.5–27.4 px` radial std in Runs #4–#5), while `beta = 0.35` opens bandwidth rapidly during saccades.
- **Trade-offs:** Still introduces measurable convergence time (~`250–600 ms`) after large gaze jumps.
- **Evidence:** Validated in [test_one_euro_filter.py](../../python_prototype/tests/test_one_euro_filter.py), [test_jitter_and_saccades.py](../../python_prototype/tests/test_jitter_and_saccades.py), and Runs #4–#5 (`1.30–2.16%` normalized fixation jitter).

---

## Decision 9 — Dedicated Blink Pipeline Separate From Ordinary Smoothing

- **Decision:** Implement an explicit blink state machine (3-rule onset detection, `_pre_blink_anchor` rollback, coordinate freeze, adaptive `0.85×` aspect reopening hysteresis, `2 frames / >= 15 ms` settle, and `OneEuroFilter2D.reanchor()`) rather than relying on the One-Euro filter to smooth out blinks.
- **Alternatives Considered:** Letting One-Euro smooth through blinks, or using a simple single-threshold blink check with `filter.reset()` on exit (tested earlier during Run #3 development).
- **Why Appropriate:** Blink occlusion is not zero-mean noise—it is a **systematic downward bias** pulling `pred_y` to `0.85–1.00` for 150–300 ms. Smoothing averages that bias into a downward drift, and calling `filter.reset()` on premature exit caused an unfiltered `alpha = 1.0` spike straight to `y = 1.000`. Separating blink gating + `reanchor()` completely eliminates the downward jump while pausing keyboard dwell timers cleanly (`TrackingState.blinking`).
- **Trade-offs:** Adds ~`32 ms` mean latency (~1 camera frame at 30 FPS) between physical eye reopening and tracking resumption, and requires maintaining rolling open-eye baselines.
- **Evidence:** Verified on real captured webcam blink trace (`reports/run3_jitter/blink_trace.csv`, 4 real blinks): max post-blink `emit_y` dropped from `1.000` to `0.0011` with `32.0 ms` mean recovery delay (`test_blink_pipeline.py`).

---

## Decision 10 — Posture Drift Must Block Keyboard Selection

- **Decision:** Detect sustained (`>= 1500 ms` at `drift_ratio >= 1.0`) or severe (`>= 1.6`) upper-cranium displacement/scale/rotation drift (excluding jaw-coupled `head_pitch`), transition to `TrackingState.posture_drift`, cap `confidence <= 0.25`, set `isSafeForSelection = false`, and auto-recover at `drift_ratio < 0.85`.
- **Alternatives Considered:** Silently continuing to emit `TRACKING` (Run #1 behavior), or including raw face position in regression to try to extrapolate across large posture shifts (caused Run #1's `0.4779` blowup).
- **Why Appropriate:** Assistive users cannot easily undo bursts of unintended keystrokes caused by a bumped tablet mount or slumped seating posture. Failing safe (blocking selection and explaining *why* via `lastDriftReason`) is far safer than silent mis-tracking.
- **Trade-offs:** If a user shifts deliberately to a new comfortable seating position outside the tolerance box (`>14%` shift, `>28%` distance change, or `>0.35 rad` rotation), they or a caregiver must return or trigger a 12-second recalibration.
- **Evidence:** Verified in Run #2 live shift tests, `test_posture_drift_state_blocks_selection_and_recovers_on_return`, and `test_talking_jaw_pitch_perturbation_has_zero_gaze_shift`.

---

## Decision 11 — On-Device Local Processing

- **Decision:** Execute camera capture, MediaPipe inference, calibration, and smoothing 100% locally on the user's device with zero network calls and zero image persistence.
- **Alternatives Considered:** Streaming camera frames to a cloud/backend Python API.
- **Why Appropriate:** Preserves biometric privacy for vulnerable patients, eliminates network RTT/jitter from a 30 FPS control loop, guarantees offline AAC availability, and avoids server/bandwidth overhead.
- **Trade-offs:** Constrained by mobile CPU/GPU thermals and battery life (mitigated via `640×480` capture, configurable `targetFps`, GPU delegate option, and `pause()`/`resume()` lifecycle hooks).
- **Evidence:** Confirmed `~28 ms` mean local CPU latency on desktop webcam; mobile thermal/FPS validation remains **pending physical Android/iOS testing**.

---

## Decision 12 — Normalized Screen Coordinates `[0.0, 1.0]`

- **Decision:** Output `x` and `y` in normalized viewport coordinates `[0.0, 1.0]` rather than raw physical pixels.
- **Alternatives Considered:** Emitting raw device pixel coordinates.
- **Why Appropriate:** *(Reasoning reconstructed from implementation + plan)* Decouples the gaze engine from screen resolution, aspect ratio, DPI scaling (`devicePixelRatio`), and monitor vs. phone screen sizes. Calibration profiles, golden test vectors, and Flutter widget hit-testing (`gaze.x * viewportWidth`, `gaze.y * viewportHeight`) remain completely resolution-independent.
- **Trade-offs:** A given normalized error (e.g., `0.10`) represents different physical pixel and millimeter errors on a 15.6" `1920×1080` laptop versus a 6.1" smartphone—so reports must always state both normalized and physical/pixel context.
- **Evidence:** Allowed seamless transition from Run #1 (`1280×720` logical canvas) to Runs #2–#5 (`1920×1080` native monitor) and Flutter logical-pixel rendering without altering engine math.

---

## Decision 13 — Strict Python ↔ Dart Algorithmic Parity via Shared Golden Vectors

- **Decision:** Maintain identical v3 math across `python_prototype/eye_assist_gaze/` and `flutter_plugin/eye_assist_gaze/lib/src/engine/`, locked by deterministic `shared/golden_test_vectors.json` (`schemaVersion: 3`).
- **Alternatives Considered:** Implementing different algorithms in Python vs. Dart, or running Python on mobile (heavy/impractical in Flutter), or duplicating math separately in Kotlin and Swift.
- **Why Appropriate:** Python enables rapid webcam prototyping, forensic CSV tracing, and 36 fast `pytest` tests; Dart executes identically on both Android and iOS without duplicating AI code in Kotlin and Swift. Golden vectors ensure that every bug fixed and validated in Python (v1 → v2 → v3 + blink recovery) is reproduced bit-for-bit (`1e-5`–`1e-6`) in Flutter.
- **Trade-offs:** Any algorithm change must be mirrored in both languages and golden vectors regenerated.
- **Evidence:** `test_golden_vectors.py` passes on Python (`1e-6`); `flutter_plugin/eye_assist_gaze/test/golden_parity_test.dart` is written and audited, **pending execution via `flutter test`** on a Flutter-equipped workstation.
