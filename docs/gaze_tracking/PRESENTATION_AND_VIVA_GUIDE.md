# Presentation & Viva Defense Guide — Gaze Tracking Subsystem (Phase 1)

This guide is designed to help you present and defend the **EyeAssist Phase 1 Gaze Tracking** subsystem clearly, confidently, and honestly before your supervisor and graduation examination committee.

---

## A. Project Explanation (How to Frame What You Built)

**In one sentence:**
> "I designed, implemented, and iteratively validated a 100% on-device RGB eye-gaze tracking engine and cross-platform Flutter plugin for EyeAssist that converts standard front-camera video into smooth, calibrated, blink-safe and posture-drift-guarded screen coordinates for hands-free assistive communication."

**From Camera to Screen in 6 Steps:**
1. **Local camera capture:** Front RGB camera captures `640×480` frames at `~30 FPS`, mirrored upright in native memory (no images stored or sent over the network).
2. **Landmark detection (MediaPipe):** Google's pre-trained on-device `FaceLandmarker` extracts 10 eye/iris landmarks, 10 eye blendshapes, and a 4×4 head-pose matrix.
3. **Invariant binocular feature engineering (custom v3):** Each iris is projected onto its own 2D orthonormal eye-corner coordinate frame normalized by eye width, then left and right eyes are fused by visibility/openness weights into **6 features** that are invariant to head tilt, translation, zoom, talking (jaw pitch), and squinting.
4. **Personalized calibration (custom v3):** An interleaved 9-point calibration filters blink/MAD outliers, applies physical scale floors and differential L2 penalties, selects $\lambda_x, \lambda_y$ via Leave-One-Target-Group-Out cross-validation, and fits separate X/Y Ridge models in milliseconds.
5. **Real-time temporal stabilization & safety (custom v3):** A velocity-adaptive **One-Euro filter** (`0.45 Hz / 0.35`) smooths fixation jitter while preserving saccade speed; a dedicated **blink state machine** freezes coordinates at the pre-blink anchor and re-anchors the filter on reopening; **jaw-free posture drift** and **3-frame face re-entry settling** cap confidence and block accidental selections.
6. **Clean Flutter handoff:** A mirrored Dart v3 engine exposes a single abstract `EyeGazeTracker` interface (`MediaPipeEyeGazeTracker` + `MockEyeGazeTracker`) emitting normalized `{x, y, confidence, timestamp}` plus `TrackingState.isSafeForSelection`.

---

## B. My Technical Contribution vs. External Libraries

Examiners always want to know what *you* built versus what came from off-the-shelf libraries. Be crystal clear:

| Component | Source / Ownership |
| :--- | :--- |
| **External Libraries / Pre-Trained Assets** | • Google MediaPipe `FaceLandmarker` (`face_landmarker.task` pre-trained 478-landmark + 52-blendshape model)<br>• OpenCV (desktop prototype UI/webcam), NumPy (Python linear solve)<br>• Android CameraX & iOS AVFoundation (OS camera APIs)<br>• Flutter SDK platform channels (`MethodChannel`, `EventChannel`) |
| **My Original Engineering & AI Contribution** | • Comparative architecture selection & modular plugin design (`eye_assist_gaze`)<br>• **6-dim binocular local eye-frame feature engineering** (invariant to roll, X/Y shift, zoom, talking jaw-pitch, and squint; eliminating v2's `2.8×` left/right collinearity jitter)<br>• **Interleaved 9-point calibration + MAD outlier rejection + scale-floored differential-penalty Ridge Regression + LOGO-CV** (pure-Dart solver + Python reference)<br>• **Forensic blink onset/freeze/reopening hysteresis & `OneEuroFilter2D.reanchor()`** (solving post-blink `emit_y = 1.0` jumps down to `0.0011` with `32 ms` mean recovery)<br>• **Jaw-free posture-drift detector, 3-frame face re-entry settling, composite confidence estimator, and selection-safety contract**<br>• **Cross-language Python ↔ Dart parity architecture** (`shared/golden_test_vectors.json`), **36 automated `pytest` tests**, **5 real-world webcam experiment runs**, and isolated Flutter Diagnostic Mode + handoff documentation |

---

## C. Standard "Why" Questions & Crisp Answers

### 1. Why did you choose MediaPipe?
MediaPipe `FaceLandmarker` is Apache-2.0 licensed, lightweight (`~3.8 MB`), runs **100% offline** on Android, iOS, and Python, works with **standard RGB front cameras** (unlike Apple ARKit which requires iOS TrueDepth IR), and outputs all three signals we need in one pass: iris centers (`468`, `473`), blink/gaze blendshapes, and a 4×4 head-pose matrix. WebGazer.js (WebView) had GPL-3.0 licensing and mobile OS WebView throttling issues behind a Flutter keyboard; commercial SDKs (Eyedid) are proprietary, black-box, and require internet license checks.

### 2. Why not train a deep learning model from scratch?
Two practical reasons: First, MediaPipe *already* provides a deep neural network trained on massive multi-subject datasets for iris and face mesh detection—re-training a raw-pixel gaze CNN from scratch requires hundreds of thousands of labeled images across diverse phones and users. Second, even published appearance CNNs still require **per-user screen calibration** to map gaze onto an arbitrary screen/camera geometry. Fitting a 6-feature regularized linear Ridge model takes milliseconds on ~248 frames from a 12-second calibration without overfitting.

### 3. Why Ridge Regression?
With only 9 distinct calibration targets, unregularized least squares (OLS) and nonlinear polynomials overfit easily to noise or millimeter head drift (as Run #1 proved). Ridge Regression adds an L2 penalty with an exact closed-form `7×7` linear solve—meaning it is deterministic, fast, runs identically in Python (`np.linalg.solve`) and 65 lines of pure Dart (`matrix_math.dart`), and supports **differential penalties** (such as `1000×` on `head_yaw → Y` to block cross-axis leakage).

### 4. Why six binocular features?
We evolved empirically from **18 features (v1)** → **14 features (v2)** → **6 binocular features (v3)**. In v1, raw face position and jaw-coupled `head_pitch` caused massive drift (`0.4779` error). In v2, removing jaw/position fixed drift (`0.1692`), but keeping left-eye, right-eye, and mean features together caused **multicollinearity** (`-7.61` vs `+17.03` weights), amplifying independent per-eye jitter by `2.8×`. Fusing both eyes by visibility/openness weights before Ridge into 6 features (`bino_u, bino_v, bino_bs_h, bino_bs_v, head_yaw, upper_face_roll`) made opposite-sign weight cancellation impossible and dropped fixation jitter to `15.5–27.4 px` at `1080p`.

### 5. Why do we need calibration?
MediaPipe only knows where your iris is inside the *camera image*, not how big your screen is, where the camera sits relative to the screen, how far away you sit, or your individual eye anatomy (*angle kappa*). A 12-second 9-point calibration learns that personal mapping and captures the neutral posture envelope used for drift safety.

### 6. Why One-Euro Filter instead of a simple moving average?
A simple moving average or fixed low-pass filter forces a bad trade-off: strong smoothing stops cursor shaking during dwell, but creates frustrating lag when jumping to a distant key; weak smoothing is fast, but leaves jittery fixations. The **One-Euro Filter** adapts its cutoff frequency to gaze speed: `min_cutoff = 0.45 Hz` keeps stationary dwell steady (`1.3–2.2%` jitter), while `beta = 0.35` opens bandwidth quickly during fast saccades.

### 7. How do you handle blinking?
Ordinary smoothing fails on blinks because eyelid closure creates a systematic downward bias (`pred_y → 0.9–1.0`). We built a dedicated blink pipeline:
1. Continuously maintain a clean `_preBlinkAnchor` and rolling open-eye aspect/blink baselines.
2. Detect blink onset immediately via static closure (`blink >= 0.42` or `aspect < 0.11`), rapid 1-frame rise (`Δblink >= 0.10` at `>= 0.26`), or `>42%` relative eye-height collapse—rolling back and freezing `(x, y)` at `_preBlinkAnchor` in `TrackingState.blinking`.
3. Require strict reopening hysteresis (`aspect >= 0.85×` baseline, relaxed blink, `|Δbino_v| <= 0.015`) across `2 frames / >= 15 ms` before exiting, then call `OneEuroFilter2D.reanchor()` (instead of `reset()`) so there is zero `alpha = 1.0` spike. Verified on 4 real webcam blinks (`blink_trace.csv`): max `emit_y = 0.0011`, `32.0 ms` mean reopen recovery.

### 8. How do you prevent accidental keyboard selection?
Two-layer safety guard: every non-tracking state (`blinking`, `posture_drift`, `no_face_detected`, `low_light_or_occluded`, `uncalibrated`, `error`) returns `TrackingState.isSafeForSelection == false`, and the Flutter keyboard dwell timer is instructed to advance **only** when `gaze.state.isSafeForSelection && gaze.confidence >= 0.60`. During brief natural blinks (`<= 350 ms`), dwell pauses rather than triggering or resetting.

### 9. What happens when the face disappears?
`GazeEngine` immediately emits `TrackingState.no_face_detected` with `confidence = 0.0` (blocking selection), holds the last coordinate, resets the One-Euro filter, and arms a **3-frame re-entry settling gate** (`reentry_settle_frames = 3`). When the face reappears at the camera border, the first 2 potentially clipped frames are held at `low_light_or_occluded` (`conf = 0.20`), and clean tracking unlocks on frame 3.

### 10. How do you detect posture drift?
We compare current **jaw-free upper-cranium geometry** (`face_center_x/y`, `inter_ocular_dist`, `head_yaw`, `upper_face_roll`) against the calibration medians—explicitly excluding `head_pitch` so speaking aloud never triggers false drift. If `drift_ratio >= 1.6` (immediate) or `>= 1.0` sustained for `1500 ms` (`>14%` shift, `>28%` distance change, or `>0.35 rad` rotation), the engine enters `TrackingState.posture_drift`, caps `confidence <= 0.25`, blocks selection, exposes `lastDriftReason`, and auto-recovers when the user returns inside `0.85`.

### 11. How do you evaluate accuracy?
We separate **internal calibration LOGO-CV** (on the 9 calibration targets) from **unseen-target evaluation** on **12 distinct interior targets** (`4×3` grid: `x ∈ {0.20..0.80}`, `y ∈ {0.22..0.78}`) immediately after a fresh calibration, using a `900 ms` settle window and **hiding the live cursor** during sampling so the user fixates on the true target rather than chasing an offset cursor. We report normalized mean/median/P95 Euclidean error, separate X and Y errors, pixel error, stationary fixation jitter, FPS, and frame latency.

### 12. Does a `10%` normalized error mean `10%` of the screen width?
**No!** That is a common misconception. Normalized Euclidean error combines normalized X (divided by screen width $W$) and normalized Y (divided by screen height $H$): $\sqrt{(\Delta x / W)^2 + (\Delta y / H)^2}$. On a `1920×1080` widescreen monitor, `10%` of height is `108 px` whereas `10%` of width is `192 px`. In Run #4 and Run #5, our horizontal error was only **`3.2%–4.4%` of screen width** (`62–85 px`), while vertical error was **`8.1%–8.7%` of screen height** (`88–94 px`), producing an overall pixel mean of **`116.6–131.8 px`**.

### 13. Is the system production-ready?
**Not yet for clinical/mobile deployment—it is handoff-ready for Flutter integration and mobile testing.** The Python v3 reference engine is fully tested (`36/36` unit/trace tests + 5 desktop webcam runs), and the Dart engine + Android/iOS bridges are implemented and code-audited. However, `flutter analyze`/`flutter test`, Android/iOS compilation, physical smartphone testing, and real virtual-keyboard dwell accuracy must still be completed on mobile hardware before calling it production-ready.

### 14. What is still untested?
1. Running `flutter analyze` and `flutter test` (including `golden_parity_test.dart`) on a machine with Flutter SDK installed.
2. Compiling and running the Android Kotlin (`CameraX` + `tasks-vision`) and iOS Swift (`AVFoundation` + `MediaPipeTasksVision`) bridges on physical phones/tablets.
3. Multi-user testing, eyeglasses glare, dim lighting, and 10-minute mobile thermal/battery endurance.
4. Actual virtual-keyboard dwell selection accuracy (key hit rate, false selection rate, WPM) once integrated into Flutter Patient Mode.

---

## D. Verbal Presentation Script (5–7 Minute Structure)

1. **Problem & Motivation (~45s):** Introduce EyeAssist's target users—people with severe motor disabilities who need hands-free communication without expensive infrared eye-tracking hardware. State Phase 1's goal: turn a standard front RGB camera into a privacy-preserving, 100% local stream of normalized screen coordinates for Flutter Patient Mode.
2. **System Architecture (~60s):** Walk through the Mermaid pipeline diagram (`SYSTEM_ARCHITECTURE.md`): Front RGB camera → on-device MediaPipe Face Landmarker (`face_landmarker.task`) → compact 33-field packet (raw video never leaves native memory) → shared Dart/Python v3 engine (6 binocular features → Ridge regression → One-Euro filter → blink/drift/confidence gates) → public `EyeGazeTracker` stream for Flutter.
3. **Key Engineering Decisions (~60s):** Highlight *why* MediaPipe + calibrated Ridge instead of WebGazer WebView or training a gaze CNN from scratch; *why* normalized coordinates and on-device execution; and *why* Python ↔ Dart golden-vector parity guarantees mobile gets the exact validated math.
4. **Iterative Scientific Engineering — Runs #1 to #5 (~90s):** Tell the real engineering story—this is your strongest defense asset:
   - **Run #1 (v1):** Revealed `0.4779` error despite `0.0488` CV—proving stationary-head posture overfitting (`+13.8×` vertical slope) and talking jaw-pitch drift.
   - **Run #2 (v2):** Local eye-corner orthonormal bases, jaw-free features, interleaved 9-point grid, scale floors, and `posture_drift` cut error by `64.6%` (`0.1692`) and fixed talking/walk-away recovery—but exposed fixation jitter from left/right collinearity (`-7.61` vs `+17.03`).
   - **Run #3 (v3 + Blink Forensics):** Binocular 6-feature fusion + velocity-adaptive One-Euro (`0.45 / 0.35`), plus capturing `blink_trace.csv` to eliminate post-blink downward jumps (`1.000` → `0.0011`, `32 ms` recovery). Also caught our own evaluation harness confounds (2-hour profile gap, short `450 ms` settle, visible cursor chasing).
   - **Runs #4 & #5 (Clean Eval & Reproducibility):** Freezing the v3 engine and fixing *only* the evaluation protocol (`900 ms` settle, hidden cursor) yielded **`0.1007`** (Run #4) and **`0.0922`** (Run #5) unseen normalized mean error (`3.2–4.4%` X, `8.1–8.7%` Y), **`15.5–27.4 px`** jitter, **`~30 FPS`**, and **`~28 ms`** latency.
5. **Honest Limitations & Next Steps (~45s):** Be upfront that validation so far is desktop webcam / single user, vertical error is ~2× horizontal (motivating spacious 4×3 or 5×3 grids + Phase 2 word prediction), and Flutter SDK tests + physical Android/iOS validation + real keyboard dwell testing are the immediate next steps for the Flutter handoff.

---

## E. Difficult Examiner Questions & Honest Answers

### Q1: "You only tested on one user and two clean sessions. How can you claim your accuracy generalizes?"
> **Answer:** "We explicitly do **not** claim statistical multi-user generalization yet. Runs #4 and #5 demonstrate single-user, single-laptop reproducibility—confirming that our improvement from Run #1 (`0.4779`) to Run #4 (`0.1007`) was not a one-off fluke, since an independent fresh session reproduced `0.0922` with nearly identical fitted eye gains (`+0.328` horizontal in both runs). Multi-user and physical-mobile testing across varied lighting and eyeglasses are explicitly listed as pending validation items in `VALIDATION_STATUS.md`."

### Q2: "In Run #3, accuracy got worse (`0.1980`) than Run #2 (`0.1692`). Did you just change the evaluation script in Run #4 to make your numbers look better?"
> **Answer:** "That is a very fair question, and we specifically investigated it before changing anything. In Run #3, calibration CV had actually *improved* (`0.1117` → `0.0809`) and P95 error improved (`0.3289` → `0.2975`), yet mean error and jitter spiked to `126.7 px`. Auditing the logs showed three objective confounds: (1) Run #3 loaded a 2-hour-old profile (`125.2 min` gap) instead of calibrating in-session, (2) a `450 ms` settle window was shorter than our new `0.45 Hz` filter's settling time—so we were literally measuring the cursor mid-glide as 'jitter', and (3) showing the live green cursor during accuracy testing caused involuntary cursor-chasing. In Run #4 we froze the gaze engine completely and fixed only those measurement defects—and then reproduced the exact result independently in Run #5 (`0.0922`, `15.45 px` jitter)."

### Q3: "How can you claim Python and Dart parity if you never ran `flutter test`?"
> **Answer:** "We carefully distinguish **code-audited parity** from **executed parity**. Every equation, constant, and edge case in Dart was mirrored line-by-line from Python v3, and we created `shared/golden_test_vectors.json` (`schemaVersion: 3`) plus `test/golden_parity_test.dart` with `1e-5` tolerances. Because the Flutter SDK is not installed on this development workstation, `flutter test` is explicitly marked **BLOCKED**—not passed—and is Step 1 in the Flutter team's verification checklist before any mobile deployment."

### Q4: "Is ~10% normalized error (and ~8.4% vertical error) actually usable on a smartphone keyboard?"
> **Answer:** "Not on a tiny 10-column mobile QWERTY keyboard—which is why our empirical measurement directly shapes the UI architecture. On a spacious **4×3 or 5×3 grid** (where each tile spans `20–25%` of screen width and `25–33%` of screen height) combined with **Phase 2 AI word prediction**, `~3.8%` horizontal error, `~8.4%` vertical error, and `~1.7%` fixation jitter are well within practical button sizes. However, we will not claim real keyboard hit rates until the Flutter keyboard is integrated and tested on physical phones."

### Q5: "Why not use a nonlinear polynomial or neural network regressor during calibration to reduce that 8.4% vertical error?"
> **Answer:** "With only 9 distinct spatial calibration points, fitting degree-2 polynomials on 6 features jumps from 7 parameters to 28 parameters per axis—creating severe overfitting risk on the noisy vertical axis (`std(bino_v) ≈ 0.016`, just 2–4 raw pixels at `640×480`). The dominant bottleneck in vertical RGB accuracy is MediaPipe's vertical iris precision under upper-eyelid occlusion, not linear model capacity. Higher-order models would need more calibration targets (increasing patient fatigue) and multi-user ablation proof before replacing linear Ridge."

### Q6: "What happens if a patient wears thick glasses or has involuntary head tremors?"
> **Answer:** "Both are real physical limitations of standard RGB eye tracking. Strong eyeglass glare can degrade MediaPipe iris landmarks, lowering `confidence` and triggering `low_light_or_occluded` so accidental selections are blocked. Small head tilts (`roll`) and mild shifts are geometrically invariant in our eye-corner basis, and talking (`head_pitch`) is ignored; large sustained tremors or shifts beyond `14%` position / `28%` distance / `0.35 rad` rotation trigger `posture_drift` to fail safe rather than typing wrong letters. Real testing with glasses and motor-impaired users remains an essential future validation step."
