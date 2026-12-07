# Algorithms & Implementation — Deep Technical Explanation (Schema v3)

This document explains every algorithm in the EyeAssist Phase 1 Gaze Tracking engine in technical detail, grounded directly in the verified Python v3 reference implementation (`python_prototype/eye_assist_gaze/`) and its code-audited Dart mirror (`flutter_plugin/eye_assist_gaze/lib/src/engine/`).

---

## 1. MediaPipe Face Landmarker Extraction

- **Why needed / Problem solved:** Standard front RGB cameras output raw pixel grids (`640×480` RGB/BGRA). Estimating gaze directly from pixels requires first locating the eyes, iris centers, eyelid closure, and 3D head orientation robustly across lighting and users.
- **How it works conceptually:** Google's pre-trained on-device `face_landmarker.task` (~3.8 MB float16 bundle, Apache 2.0) runs a face detector followed by a 478-point 3D facial mesh regressor (with 10 dedicated iris refinement landmarks), a 52-channel ARKit-compatible facial expression blendshape classifier, and a canonical 3D face solver producing a 4×4 rigid head-pose transformation matrix.
- **How implemented in EyeAssist:**
  - Captures `640×480` frames mirrored horizontally (so viewer-left = `0.0`, viewer-right = `1.0`) and rotated upright.
  - Configures `numFaces = 1`, `outputFaceBlendshapes = true`, `outputFacialTransformationMatrixes = true`, and confidence thresholds `0.5` (`minFaceDetectionConfidence`, `minFacePresenceConfidence`, `minTrackingConfidence`).
  - Extracts 10 landmarks (20 normalized `[0, 1]` coordinates):
    - **Eye 1 (viewer-left / subject-right):** outer `33`, inner `133`, upper lid `159`, lower lid `145`, iris center `468`.
    - **Eye 2 (viewer-right / subject-left):** inner `362`, outer `263`, upper lid `386`, lower lid `374`, iris center `473`.
  - Extracts 10 eye blendshapes in `[0, 1]`: `eyeBlinkLeft/Right`, `eyeLookIn/Out/Up/DownLeft/Right`.
  - Decomposes the 3×3 rotation submatrix $R$ of the 4×4 facial transformation matrix into Euler angles $(\text{yaw}, \text{pitch}, \text{roll})$ in radians:
    $$s_y = \sqrt{r_{00}^2 + r_{10}^2}, \quad \text{pitch} = \operatorname{atan2}(r_{21}, r_{22}), \quad \text{yaw} = \operatorname{atan2}(-r_{20}, s_y), \quad \text{roll} = \operatorname{atan2}(r_{10}, r_{00})$$
    (with gimbal-lock fallback when $s_y \le 10^{-6}$: $\text{pitch} = \operatorname{atan2}(-r_{12}, r_{11})$, $\text{roll} = 0$).
  - **Cross-platform matrix layout alignment:** Python MediaPipe returns row-major arrays (`r_{ij} = m[4i + j]`), whereas Android (`FloatArray`) and iOS (`TransformMatrix`) store **column-major** 4×4 matrices (`m[col * 4 + row]` on Android; `mat.value(atRow:column:)` on iOS). All three extract identical angles.
- **Inputs / Outputs:** Mirrored upright RGB/BGRA image + strictly monotonic timestamp → `RawFaceFeatures` (33 numeric fields + `timestampMs` + `faceDetected`).
- **Failure cases / Limitations:** Strong backlighting, dark rooms, heavy glasses glare, partial camera-edge cropping, or deep downward gaze (eyelid covering iris) degrade iris landmark accuracy.
- **Files & Tests:** [mediapipe_source.py](../../python_prototype/eye_assist_gaze/mediapipe_source.py), [FeaturePacketMapper.kt](../../flutter_plugin/eye_assist_gaze/android/src/main/kotlin/com/eyeassist/gaze/FeaturePacketMapper.kt), [FeaturePacketMapper.swift](../../flutter_plugin/eye_assist_gaze/ios/Classes/FeaturePacketMapper.swift), `test_euler_identity_matrix_returns_zeros` in [test_feature_engineering.py](../../python_prototype/tests/test_feature_engineering.py).

---

## 2. Feature Engineering & the Six Binocular Features (`FEATURE_DIM = 6`)

- **Why needed / Problem solved:** Raw image-space iris coordinates `(iris_x, iris_y)` change whenever the user shifts their head left/right, leans closer/farther, tilts their head, squints, or talks. Furthermore, feeding separate left-eye and right-eye features simultaneously into regression (as in v1/v2) caused **collinearity** where Ridge assigned large opposite-sign weights (`-7.61` vs `+17.03` in Run #2), amplifying independent per-eye MediaPipe landmark jitter by `2.8×`.
- **How it works conceptually:**
  1. **Local 2D orthonormal eye-corner frame:** For each eye, construct a unit vector $\vec{u}_k$ along the eye corners and its perpendicular $\vec{v}_k = (-u_{ky}, u_{kx})$, normalized by eye width $w_k = \max(\|\Delta \text{corners}\|_2, 10^{-6})$:
     - Eye 1: $\Delta_1 = \text{inner}(133) - \text{outer}(33)$, midpoint $M_1 = \tfrac{1}{2}(\text{outer} + \text{inner})$.
     - Eye 2: $\Delta_2 = \text{outer}(263) - \text{inner}(362)$, midpoint $M_2 = \tfrac{1}{2}(\text{inner} + \text{outer})$.
     - Project iris center $I_k$ into this eye-local coordinate system:
       $$u_1 = \frac{(I_1 - \text{outer}_1) \cdot \vec{u}_1}{w_1}, \qquad v_1 = \frac{(I_1 - M_1) \cdot \vec{v}_1}{w_1}$$
       $$u_2 = \frac{(I_2 - \text{inner}_2) \cdot \vec{u}_2}{w_2}, \qquad v_2 = \frac{(I_2 - M_2) \cdot \vec{v}_2}{w_2}$$
     Because both $u_k$ and $v_k$ are projected onto the rotated eye-corner axes and divided by **eye width** $w_k$ (never eyelid height), they are geometrically invariant to 2D head roll, X/Y translation, camera zoom, and partial squinting.
  2. **Directional gaze blendshape differentials:**
     $$\text{bs}_{L,h} = \text{lookOut}_L - \text{lookIn}_L, \quad \text{bs}_{L,v} = \text{lookDown}_L - \text{lookUp}_L$$
     $$\text{bs}_{R,h} = \text{lookIn}_R - \text{lookOut}_R, \quad \text{bs}_{R,v} = \text{lookDown}_R - \text{lookUp}_R$$
  3. **Visibility & openness-weighted binocular fusion:** Compute per-eye quality weight:
     $$q_1 = w_1 \cdot \max(0.20, 1 - \text{clamp}_{[0,1]}(\text{eyeBlinkLeft})), \qquad q_2 = w_2 \cdot \max(0.20, 1 - \text{clamp}_{[0,1]}(\text{eyeBlinkRight}))$$
     When both eyes are equally visible and open, $q_1 \approx q_2$ gives a 50/50 average (canceling uncorrelated per-eye noise by $\approx 1/\sqrt{2}$); if one eye is partially turned away or narrowed, the cleaner eye receives more weight:
     $$\text{bino\_u} = \frac{q_1 u_1 + q_2 u_2}{q_1 + q_2}, \quad \text{bino\_v} = \frac{q_1 v_1 + q_2 v_2}{q_1 + q_2}, \quad \text{bino\_bs\_h} = \frac{q_1 \text{bs}_{L,h} + q_2 \text{bs}_{R,h}}{q_1 + q_2}, \quad \text{bino\_bs\_v} = \frac{q_1 \text{bs}_{L,v} + q_2 \text{bs}_{R,v}}{q_1 + q_2}$$
  4. **Jaw-free head orientation terms:** `head_yaw` (from the 4×4 matrix) and `upper_face_roll` computed strictly from outer eye corners (`33` → `263`): $\operatorname{atan2}(y_{263} - y_{33}, \max(x_{263} - x_{33}, 10^{-6}))$. **Jaw-coupled `head_pitch` is intentionally excluded** so speaking does not shift vertical gaze.
- **Exact 6-Element Feature Vector:**
  $$\mathbf{f} = [\text{bino\_u},\; \text{bino\_v},\; \text{bino\_bs\_h},\; \text{bino\_bs\_v},\; \text{head\_yaw},\; \text{upper\_face\_roll}] \in \mathbb{R}^6$$
- **Additional Non-Regression Diagnostics Returned (`ExtractedFeatures`):** `eye1_width`, `eye2_width`, `eye1_aspect_ratio` ($h_1 / w_1$), `eye2_aspect_ratio` ($h_2 / w_2$), `face_center_x`, `face_center_y`, `upper_face_roll`, `inter_ocular_dist`, `eye_h_disagreement` ($|u_1 - u_2|$), `eye_v_disagreement` ($|v_1 - v_2|$).
- **Failure cases / Limitations:** Vertical iris travel $v_k$ spans only ~`0.015–0.020` standard deviation (`~2–4` pixels at `640×480`), making `bino_v` inherently noisier than `bino_u` (`~0.085` std).
- **Files & Tests:** [feature_engineering.py](../../python_prototype/eye_assist_gaze/feature_engineering.py), [feature_engineering.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/feature_engineering.dart), [test_feature_engineering.py](../../python_prototype/tests/test_feature_engineering.py), `test_binocular_fusion_reduces_independent_per_eye_jitter` in [test_jitter_and_saccades.py](../../python_prototype/tests/test_jitter_and_saccades.py).

---

## 3. Calibration Sampling, Target Ordering & Outlier Rejection

- **Why needed / Problem solved:** Every person has different eye geometry, inter-pupillary distance, camera mounting height/angle, and screen aspect ratio. Raw iris ratios cannot map accurately to screen coordinates without per-user calibration. Additionally, in Run #1, a monotonic top-to-bottom 9-point grid allowed slow posture settling over time to correlate spuriously with vertical target $Y$.
- **How implemented:**
  - **Interleaved 9-point grid** (`standard_calibration_grid(9)` in [mock_source.py](../../python_prototype/eye_assist_gaze/mock_source.py#L143-L180) and [example/lib/main.dart](../../flutter_plugin/eye_assist_gaze/example/lib/main.dart#L69-L79)):
    `(0.50, 0.50)` → `(0.10, 0.12)` → `(0.90, 0.88)` → `(0.90, 0.12)` → `(0.10, 0.88)` → `(0.50, 0.12)` → `(0.50, 0.88)` → `(0.10, 0.50)` → `(0.90, 0.50)`.
    (A 5-point quick grid is also supported in Python.)
  - **Per-target capture timings:**
    - Flutter `captureCalibrationPoint` defaults: `settleDuration = 350 ms`, `captureDuration = 1000 ms`, `minValidFrames = 8`.
    - Python `run_webcam_prototype.py`: `450 ms` settle, `1000 ms` capture (`1500 ms` for optional center comfort dot).
  - **Frame-level validity filter (`add_target_frames`):** Drops frames where `!face_detected`, `eye_blink_left >= blink_threshold` or `eye_blink_right >= blink_threshold` (`0.42` passed by engine/harness; `0.50` default arg), `eye_width < 0.012`, or `eye_aspect_ratio < min_eye_aspect_ratio` (`0.11` passed by engine/harness; `0.09` default arg).
  - **Per-target MAD outlier filter (`_filter_target_outliers_mad`):** Computes Euclidean distance $d_i$ of each sample's `(bino_u, bino_v)` from the target median, computes $\text{MAD} = \text{median}(|d_i - \text{median}(d)|)$, and rejects frames with $d_i > \text{median}(d) + 2.5 \cdot (1.4826 \cdot \text{MAD})$ (always retaining at least the 3 closest samples if `len > 3`).
- **Inputs / Outputs:** Sequences of `RawFaceFeatures` tagged with `(target_x, target_y)` → cleaned `CalibrationSample` groups (minimum 4 distinct valid targets required by `fit()`).
- **Failure cases / Limitations:** If a user blinks throughout the 1-second capture window or looks at the wrong dot, a target group may collect too few frames or biased features; Flutter callers must check `captureCalibrationPoint()`'s `bool` return value and `CalibrationReport.isAcceptable`.
- **Files & Tests:** [ridge_calibrator.py](../../python_prototype/eye_assist_gaze/ridge_calibrator.py#L58-L194), [ridge_calibrator.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/ridge_calibrator.dart#L102-L312), `test_mad_outlier_rejection_resists_corrupted_calibration_frames` and `test_calibration_requires_at_least_four_targets` in [test_ridge_calibrator.py](../../python_prototype/tests/test_ridge_calibrator.py).

---

## 4. Ridge Regression, Scale-Floored Standardization & LOGO-CV

- **Why needed / Problem solved:** With ~9 distinct spatial targets (~240–250 frames), ordinary least squares (OLS) overfits to subtle feature noise or micro-posture drift during calibration. Moreover, when a motor-impaired user holds their head still during calibration, the empirical standard deviation of `head_yaw` or `upper_face_roll` can be tiny (`~0.005 rad`), so standard z-scoring divides noise by `~0.005` and blows up weights during real head movement.
- **Mathematical formulation:**
  1. **Scale-floored standardization (`_compute_standardizer`):** For each feature $j \in \{0,\dots,5\}$:
     $$\mu_j = \frac{1}{N}\sum_{i=1}^N f_{ij}, \qquad \sigma_j = \max\!\left(\sqrt{\frac{1}{N}\sum_{i=1}^N (f_{ij}-\mu_j)^2},\; \sigma_{\min, j}\right), \qquad z_{ij} = \frac{f_{ij} - \mu_j}{\sigma_j}$$
     Exact `FEATURE_MIN_STD` floors: `(0.010, 0.008, 0.025, 0.025, 0.250, 0.250)` — enforcing a `0.25 rad` (`~14.3°`) physical floor on `head_yaw` and `upper_face_roll`.
  2. **Weighted Ridge normal equations with unpenalized intercept (`_solve_weighted_ridge_unpenalized_intercept`):** Let $X_{\text{aug}} = [\mathbf{1},\; Z] \in \mathbb{R}^{N \times 7}$ and $M = \operatorname{diag}(10^{-9},\; \lambda m_0,\; \dots,\; \lambda m_5)$:
     $$\hat{\mathbf{w}} = \arg\min_{\mathbf{w}} \|X_{\text{aug}}\mathbf{w} - \mathbf{y}\|_2^2 + \lambda \sum_{j=0}^{5} m_j w_{j+1}^2 \implies \left(X_{\text{aug}}^\top X_{\text{aug}} + M\right)\hat{\mathbf{w}} = X_{\text{aug}}^\top \mathbf{y}$$
     Solved independently for $X$ and $Y$ using `np.linalg.solve` (Python) and Gaussian elimination with partial pivoting in [matrix_math.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/matrix_math.dart) (Dart).
  3. **Leave-One-Target-Group-Out Cross-Validation (LOGO-CV):** For each $\lambda \in \{0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0\}$, holds out all frames of one calibration target group at a time (re-fitting the standardizer strictly inside each training fold to prevent leakage), predicts the held-out target, and picks $\lambda^*$ minimizing out-of-fold MSE.
  4. **Inference (`predict_from_profile`):**
     $$\hat{x} = w_{x,0} + \sum_{j=0}^{5} w_{x,j+1}\frac{f_j - \mu_j}{\sigma_j}, \qquad \hat{y} = w_{y,0} + \sum_{j=0}^{5} w_{y,j+1}\frac{f_j - \mu_j}{\sigma_j}$$
     followed by clamping to `[0.0, 1.0]` inside `GazeEngine.process_frame`.
- **Neutral Posture Snapshot:** `fit()` also stores medians of `face_center_x`, `face_center_y`, `head_yaw`, `upper_face_roll`, and `inter_ocular_dist` into `CalibrationProfile` (`version = 3`).
- **Acceptance threshold:** `acceptable_cv_error = 0.14` (mean out-of-fold target-centroid Euclidean error in normalized space).
- **Failure cases / Limitations:** Linear mapping cannot capture severe nonlinear lens distortion or extreme gaze angles beyond the calibrated `[0.10..0.90] × [0.12..0.88]` grid.
- **Files & Tests:** [ridge_calibrator.py](../../python_prototype/eye_assist_gaze/ridge_calibrator.py), [ridge_calibrator.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/ridge_calibrator.dart), [matrix_math.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/matrix_math.dart), [test_ridge_calibrator.py](../../python_prototype/tests/test_ridge_calibrator.py).

---

## 5. Differential Penalties & Cross-Axis Regularization

- **Why needed / Problem solved:** Standard isotropic Ridge ($\lambda I$) penalizes primary gaze features equally with noisy cross-axis or head-pose terms. In practice, horizontal iris noise (`bino_u`) should not leak into vertical screen $Y$, and horizontal head turn (`head_yaw`) must not couple into vertical screen $Y$.
- **Exact v3 Multipliers:**
  - `PENALTY_MULTIPLIERS_X = (1.0, 4.0, 1.0, 4.0, 12.0, 12.0)` — `1×` on horizontal eye terms (`bino_u`, `bino_bs_h`), `4×` on vertical cross-axis eye terms (`bino_v`, `bino_bs_v`), `12×` on head terms (`head_yaw`, `upper_face_roll`).
  - `PENALTY_MULTIPLIERS_Y = (4.0, 1.0, 4.0, 1.0, 1000.0, 12.0)` — `1×` on vertical eye terms (`bino_v`, `bino_bs_v`), `4×` on horizontal cross-axis terms, **`1000×` on `head_yaw`** (effectively blocking yaw→Y leakage, verified by `weightsY[5] ≈ 1e-5` to `1e-4` in Runs #3–#5 profiles), and `12×` on `upper_face_roll`.
- **Trade-off:** Strong regularization on head pose protects stationary-head users from overfitting, at the cost of intentionally limiting compensation for large deliberate head turns (which are instead caught safely by `posture_drift`).
- **Files & Tests:** [ridge_calibrator.py](../../python_prototype/eye_assist_gaze/ridge_calibrator.py#L35-L40), [ridge_calibrator.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/ridge_calibrator.dart#L29-L35), [test_posture_and_recovery.py](../../python_prototype/tests/test_posture_and_recovery.py).

---

## 6. One-Euro Filter & Velocity-Adaptive Smoothing

- **Why needed / Problem solved:** Raw Ridge predictions jitter every frame due to sub-pixel iris landmark noise, making stationary dwell selection unstable. A naive moving average or low fixed cutoff reduces jitter but causes unacceptable sluggish lag when jumping between distant keyboard keys (saccades).
- **How it works conceptually (Casiez et al., CHI 2012):** Applies an exponential low-pass filter whose cutoff frequency $f_c$ scales linearly with the filtered speed $|\hat{\dot{x}}|$:
  $$\alpha(f_c, \Delta t) = \frac{1}{1 + \frac{\tau}{\Delta t}}, \qquad \tau = \frac{1}{2\pi f_c}$$
  $$\dot{x}_t = \frac{x_t - \hat{x}_{t-1}}{\Delta t}, \qquad \hat{\dot{x}}_t = \alpha(f_{c,d}, \Delta t)\,\dot{x}_t + (1 - \alpha(f_{c,d}, \Delta t))\,\hat{\dot{x}}_{t-1}$$
  $$f_c = f_{c,\min} + \beta\,|\hat{\dot{x}}_t|, \qquad \hat{x}_t = \alpha(f_c, \Delta t)\,x_t + (1 - \alpha(f_c, \Delta t))\,\hat{x}_{t-1}$$
  When the eye is fixating ($\hat{\dot{x}}_t \approx 0$), $f_c \approx f_{c,\min} = 0.45\text{ Hz}$ strongly damps jitter (`α ≈ 0.086` at `30 FPS`). When the eye makes a rapid saccade, $|\hat{\dot{x}}_t|$ rises and $\beta = 0.35$ increases $f_c$, allowing rapid tracking.
- **Exact v3 Parameters (`GazeTrackerConfig`):**
  - `smoothing_min_cutoff = 0.45` Hz (lowered from `1.0` in v1/v2 to improve dwell steadiness).
  - `smoothing_beta = 0.35` (raised from `0.05` in v1/v2 to keep saccades snappy despite lower `min_cutoff`).
  - `smoothing_d_cutoff = 1.0` Hz.
  - Non-positive timestamp guard: if $\Delta t \le 10^{-6}\text{ s}$, falls back to $\Delta t = 1/30\text{ s}$.
- **Failure cases / Limitations:** Immediately after a large saccade, the filter still requires ~`250–600 ms` to converge fully to the new target (which is why unseen-target accuracy evaluation uses a `900 ms` settling window).
- **Files & Tests:** [one_euro_filter.py](../../python_prototype/eye_assist_gaze/one_euro_filter.py), [one_euro_filter.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/one_euro_filter.dart), [test_one_euro_filter.py](../../python_prototype/tests/test_one_euro_filter.py), [test_jitter_and_saccades.py](../../python_prototype/tests/test_jitter_and_saccades.py).

---

## 7. Filter Reanchoring (`reanchor`) & Fixation Stability

- **Why needed / Problem solved:** During Run #3 blink forensics (`blink_trace.csv`), resetting the One-Euro filter via `reset()` on blink exit caused the very first post-blink frame to pass through with **$\alpha = 1.0$ (completely unfiltered)**—meaning any residual eyelid-reopening vertical transient (`raw_y = 0.8–1.0`) snapped the cursor straight to the bottom of the screen!
- **How implemented (`OneEuroFilter1D.reanchor` / `OneEuroFilter2D.reanchor`):**
  Instead of clearing filter state on blink exit, `GazeEngine` calls:
  ```python
  self._filter.reanchor(self._last_valid_x, self._last_valid_y, max(0, ts - 33))
  ```
  `reanchor()` seeds `_x_filter` at the clean pre-blink coordinate, seeds `_dx_filter` at `0.0` velocity, and sets `_last_timestamp_sec` to `33 ms` earlier. On the first live tracking frame, the filter smoothly blends from the clean pre-blink anchor (`α ≈ 0.086` for stationary noise) while still responding cleanly via `beta = 0.35` if the user genuinely looked at a new target during the blink.
- **Files & Tests:** [one_euro_filter.py](../../python_prototype/eye_assist_gaze/one_euro_filter.py#L60-L66), [engine.py](../../python_prototype/eye_assist_gaze/engine.py#L207-L210), `test_real_recorded_blink_trace_has_zero_post_blink_downward_spike` and `test_post_blink_new_target_responsiveness_latency` in [test_blink_pipeline.py](../../python_prototype/tests/test_blink_pipeline.py).

---

## 8. Blink Onset Detection, Anchor Freezing & Reopening Hysteresis

- **Why needed / Problem solved:** During a natural blink, the upper eyelid descends across the iris before `eyeBlinkLeft/Right` peaks, and rises slowly on reopening. MediaPipe pulls the occluded iris landmark downward, making raw `pred_y` spike toward `0.90–1.00`. Ordinary smoothing cannot prevent this because the corruption lasts 5–10 frames.
- **How implemented (`is_blinking`, `is_blink_cleared`, `GazeEngine`):**
  1. **Rolling open-eye baseline (`_update_open_eye_baseline`):** On clean open frames (`max_blink < 0.22` and `min_aspect >= 0.11`), saves `_pre_blink_anchor = (sx, sy)` and updates exponential moving baselines (`0.95 * old + 0.05 * new`) for `_open_aspect_baseline` and `_open_blink_baseline`.
  2. **3-rule blink entry (`is_blinking`):** Enters `TrackingState.BLINKING` if ANY of:
     - Static closure: `max_blink >= 0.42` (`blink_threshold`) OR `min_aspect < 0.11` (`min_eye_aspect_ratio`).
     - Rapid 1-frame onset: `(max_blink - prev_max_blink) >= 0.10` (`blink_onset_delta`) AND `max_blink >= 0.26` (`blink_onset_min_level`).
     - Sharp eye-height collapse (catches lagging blendshapes): `min_aspect < 0.58 * _open_aspect_baseline` (`blink_aspect_drop_ratio`).
     On entry, rolls back `(_last_valid_x, _last_valid_y)` to `_pre_blink_anchor` so even 1 pre-onset frame (`0.22 <= blink < 0.26`) is erased.
  3. **Hold confidence:** Emits `confidence = 0.25` for blinks `<= 350 ms` (`max_blink_hold_ms`) and drops to `0.05` if eyes remain closed longer.
  4. **Strict reopening hysteresis (`is_blink_cleared`):** A frame is considered reopened ONLY if ALL hold:
     - `max_blink < min(0.25, _open_blink_baseline + 0.08)` (`blink_exit_threshold`)
     - `min_aspect >= 0.11` AND `min_aspect >= 0.85 * _open_aspect_baseline` (`blink_aspect_exit_ratio`)
     - Not rising again (`blink_delta < 0.10` or `max_blink < 0.26`)
     - Vertical iris stability: `|bino_v - prev_bino_v| <= 0.015` (`blink_recovery_max_v_delta`).
  5. **Recovery settle window:** Requires `blink_recovery_frames = 2` consecutive cleared frames spanning `>= blink_recovery_min_ms = 15 ms` before exiting `BLINKING` and calling `reanchor()`.
  6. **Mild-squint safety escape:** If a user intentionally shifts into a sustained mild squint (`max_blink < 0.25`, `min_aspect >= max(0.11, 0.70 * _open_aspect_baseline)`) for `>= 400 ms`, `cleared` is forced `True` so the tracker never gets stuck in `BLINKING`.
- **Empirical verification (`blink_trace.csv`, 4 real blinks):** Reduced max post-blink `emit_y` from `1.000` to `0.0011` (`< 0.02` assertion) with `32.0 ms` mean reopen-to-tracking latency (reduced from `73.3 ms` when settle was `3 frames / 60 ms`).
- **Files & Tests:** [confidence.py](../../python_prototype/eye_assist_gaze/confidence.py#L15-L81), [engine.py](../../python_prototype/eye_assist_gaze/engine.py#L130-L231), [test_blink_pipeline.py](../../python_prototype/tests/test_blink_pipeline.py).

---

## 9. Deterministic Confidence Estimation (`estimate_confidence`)

- **Why needed / Problem solved:** Downstream Flutter dwell timers need a continuous reliability score in `[0.0, 1.0]` to gate selections and display tracking health visually.
- **Exact formula ([confidence.py](../../python_prototype/eye_assist_gaze/confidence.py#L127-L166)):**
  - Immediate `0.0` if `!face_detected` or `min_w < min_eye_width (0.012)`.
  - Five sub-scores clamped to `[0.0, 1.0]`:
    1. `visibility_score` $= \operatorname{clamp}(\text{min\_w} / (2.5 \times 0.012))$
    2. `openness_score` $= \operatorname{clamp}(1 - (\text{max\_blink} / 0.42) \times 0.65)$
    3. `consistency_score` $= \operatorname{clamp}(1 - \max(0, \sqrt{\Delta u^2 + \Delta v^2} - 0.12) / 0.35)$
    4. `posture_score` $= \operatorname{clamp}(1 - \max(0, \text{drift\_ratio} - 0.35) / 0.95)$
    5. `cal_score` $= \operatorname{clamp}(1 - 2 \cdot \text{cv\_mean\_error},\; 0.35,\; 1.0)$
  - **If uncalibrated (`profile is None`):** $\operatorname{clamp}(0.4 \cdot \text{visibility} \cdot \text{openness} \cdot \text{consistency})$ (capped at `<= 0.40`).
  - **If calibrated:**
    $$\text{composite} = 0.20\,\text{vis} + 0.25\,\text{open} + 0.15\,\text{cons} + 0.30\,\text{posture} + 0.10\,\text{cal}$$
    $$\text{confidence} = \operatorname{clamp}\!\left(\text{composite} \cdot \left(0.35 + 0.65 \cdot \min(\text{vis}, \text{posture})\right)\right)$$
- **Failure cases / Limitations:** Confidence reflects geometric/posture signal quality, not ground-truth screen accuracy—a poorly focused calibration dot that still fits cleanly could report high confidence while offset.
- **Files & Tests:** [confidence.py](../../python_prototype/eye_assist_gaze/confidence.py#L127-L166), [confidence_estimator.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/confidence_estimator.dart#L135-L180), [test_engine_end_to_end.py](../../python_prototype/tests/test_engine_end_to_end.py).

---

## 10. Posture Drift Detection & Confidence Caps

- **Why needed / Problem solved:** Without head-position features in regression, small shifts stay safe, but large shifts (leaning far forward/back, sliding sideways out of seat, rotating head sharply) change camera perspective beyond what calibration covers. Silently emitting `TRACKING` while off-target would cause wrong key selections.
- **Exact formula (`compute_posture_drift`):** Computes four normalized ratios against the calibrated median neutral envelope (explicitly **excluding jaw-sensitive `head_pitch`**):
  $$r_x = \frac{|c_x - c_{x,0}|}{0.14}, \quad r_y = \frac{|c_y - c_{y,0}|}{0.14}, \quad r_{\text{scale}} = \frac{|\text{IOD} - \text{IOD}_0| / \text{IOD}_0}{0.28}, \quad r_{\text{angle}} = \frac{\sqrt{(\text{yaw}-\text{yaw}_0)^2 + (\text{roll}-\text{roll}_0)^2}}{0.35}$$
  $$\text{drift\_ratio} = \max(r_x, r_y, r_{\text{scale}}, r_{\text{angle}})$$
- **Hysteresis & Safety Cap (`GazeEngine`):**
  - Enters `POSTURE_DRIFT` immediately if `drift_ratio >= 1.6`, or after `1500 ms` (`posture_drift_sustain_ms`) sustained at `>= 1.0`.
  - While active: emits `state = posture_drift`, caps `confidence = min(conf, 0.25)`, sets `isSafeForSelection = false`, and exposes the dominant axis message in `lastDriftReason`.
  - Auto-recovers to `TRACKING` when `drift_ratio < 0.85`.
- **Files & Tests:** [confidence.py](../../python_prototype/eye_assist_gaze/confidence.py#L84-L124), [engine.py](../../python_prototype/eye_assist_gaze/engine.py#L262-L303), `test_posture_drift_state_blocks_selection_and_recovers_on_return` and `test_talking_jaw_pitch_perturbation_has_zero_gaze_shift` in [test_posture_and_recovery.py](../../python_prototype/tests/test_posture_and_recovery.py).

---

## 11. Face Loss & Re-Entry Recovery

- **Why needed / Problem solved:** When a user leans away or a caregiver momentarily crosses the camera, the first 1–2 frames as the face re-enters the frame edge often have distorted or partially clipped eye landmarks.
- **How implemented (`_on_tracking_interrupted` and re-entry gate in `GazeEngine`):**
  - Triggered when `!raw.face_detected` (`NO_FACE_DETECTED`, `conf = 0.0`) or `min(eye1_width, eye2_width) < 0.012` (`LOW_LIGHT_OR_OCCLUDED`, `conf = 0.0`).
  - Resets `OneEuroFilter2D`, clears blink/drift timers, and sets `_needs_reentry_settle = True`, `_reentry_valid_streak = 0`.
  - Upon face return, holds `(_last_valid_x, _last_valid_y)` with `state = LOW_LIGHT_OR_OCCLUDED` and `confidence = 0.20` for frames 1 and 2 (`reentry_settle_frames = 3`). On frame 3, clears `_needs_reentry_settle`, resets the filter cleanly, and resumes calibrated tracking.
- **Files & Tests:** [engine.py](../../python_prototype/eye_assist_gaze/engine.py#L90-L129), [engine.py](../../python_prototype/eye_assist_gaze/engine.py#L232-L245), `test_face_loss_resets_filter_and_suppresses_reentry_edge_transients` in [test_posture_and_recovery.py](../../python_prototype/tests/test_posture_and_recovery.py).

---

## 12. Safe-for-Selection State Handling

- **Why needed / Problem solved:** In assistive AAC communication, an accidental key press (false positive during a blink, face loss, or posture shift) is far more frustrating than a brief pause.
- **How implemented:**
  - Dart [TrackingState.isSafeForSelection](../../flutter_plugin/eye_assist_gaze/lib/src/models/tracking_state.dart#L17):
    ```dart
    bool get isSafeForSelection => this == TrackingState.tracking;
    ```
  - Combined with the recommended dwell guard:
    ```dart
    final bool canAdvanceDwell = gaze.state.isSafeForSelection && gaze.confidence >= 0.60;
    ```
  - Guarantees that **no non-tracking state** (`blinking`, `postureDrift`, `noFaceDetected`, `lowLightOrOccluded`, `uncalibrated`, `uninitialized`, `error`) can ever advance or fire a virtual keyboard selection.
- **Files & Tests:** [tracking_state.dart](../../flutter_plugin/eye_assist_gaze/lib/src/models/tracking_state.dart), `TrackingState.isSafeForSelection` test in [gaze_engine_test.dart](../../flutter_plugin/eye_assist_gaze/test/gaze_engine_test.dart#L175-L180) *(code-audited; Dart test execution pending Flutter SDK)*.
