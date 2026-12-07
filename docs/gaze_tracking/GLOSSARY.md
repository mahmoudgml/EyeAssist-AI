# Glossary — Gaze Tracking Technical Terms

Each entry begins with a **plain-language explanation** followed by its **formal technical definition** and how it applies in EyeAssist (Phase 1, Schema v3).

---

- **Binocular Features**
  - *Simple language:* Combining measurements from both the left and right eyes into one shared signal instead of treating each eye separately.
  - *Technical definition:* Visibility- and openness-weighted fusion of left-eye and right-eye iris displacement ratios and gaze blendshapes ($q_i = w_i \cdot \max(0.20, 1 - \text{blink}_i)$), producing `[bino_u, bino_v, bino_bs_h, bino_bs_v]` in `feature_engineering.py/.dart`. Eliminates left-vs-right regression multicollinearity and averages out independent per-eye landmark noise.

- **Blendshapes**
  - *Simple language:* Scores from `0.0` to `1.0` describing how strongly a facial expression or eye movement is happening (like blinking or looking down).
  - *Technical definition:* 52 ARKit-compatible continuous activation coefficients predicted by MediaPipe `FaceLandmarker`; EyeAssist uses `eyeBlinkLeft/Right` and directional `eyeLookIn/Out/Up/DownLeft/Right`.

- **Calibration**
  - *Simple language:* A short ~12-second setup where the user looks at 9 dots on screen so the system learns how *their* eyes map to *their* screen.
  - *Technical definition:* Supervised per-user parameter estimation that collects labeled `(feature vector, known screen target)` pairs across an interleaved 9-point (or 5-point) grid and fits a personalized `CalibrationProfile` (`version = 3`).

- **Confidence**
  - *Simple language:* A score from `0%` to `100%` (`0.0` to `1.0`) telling the app how trustworthy the current gaze estimate is.
  - *Technical definition:* Deterministic composite reliability score computed by `estimate_confidence()` from eye width visibility, eye openness, inter-eye consistency, posture proximity to the calibrated neutral envelope, and calibration CV error—capped at `<= 0.25` during `posture_drift` and `0.0` on face loss/occlusion.

- **Cross-Validation (LOGO-CV)**
  - *Simple language:* Testing how well the calibration predicts each dot when that dot was hidden during fitting.
  - *Technical definition:* Leave-One-Target-Group-Out Cross-Validation (`_select_lambda_logo_cv`), which holds out all frames from one calibration target at a time (re-fitting the standardizer inside each fold) to select optimal L2 penalties $\lambda_x, \lambda_y$ and compute `CalibrationReport.meanNormalizedError`.

- **Dwell Time**
  - *Simple language:* How long the user must hold their gaze steady on a keyboard button (for example, `600–1000 ms`) to "press" it without hands.
  - *Technical definition:* Temporal integration threshold owned by the Flutter Patient Mode virtual keyboard UI; EyeAssist guards it via `gaze.state.isSafeForSelection && gaze.confidence >= 0.60`.

- **Feature Engineering**
  - *Simple language:* Converting raw camera dot positions into smart, stable numbers that stay accurate even when you tilt your head, lean slightly, or squint.
  - *Technical definition:* Deterministic transformation of 33 raw MediaPipe outputs (`RawFaceFeatures`) into a 6-dimensional roll-, translation-, zoom-, jaw-, and squint-invariant vector in local orthonormal eye-corner coordinates (`extract_features()`).

- **Fixation**
  - *Simple language:* Holding your eyes still on one spot (like reading a word or dwelling on a key).
  - *Technical definition:* A period of low ocular velocity where gaze remains anchored near a single screen target; during fixation, the One-Euro filter operates near `min_cutoff = 0.45 Hz` to suppress jitter.

- **FPS (Frames Per Second)**
  - *Simple language:* How many camera images the system processes every second (higher means smoother motion; `30 FPS` is standard webcam speed).
  - *Technical definition:* Sustained end-to-end throughput of camera capture, MediaPipe landmarking, and `GazeEngine.process_frame()` in frames per second (`29.98–29.99 FPS` measured on desktop webcam in Runs #4–#5).

- **Gaze Estimation**
  - *Simple language:* Figuring out which point `(x, y)` on the screen a person is looking at from camera video.
  - *Technical definition:* Mapping ocular and head-pose visual signals to continuous normalized 2D screen coordinates `(x, y) ∈ [0, 1]²` (distinct from discrete virtual keyboard selection).

- **Generalization**
  - *Simple language:* How accurately the calibrated system works on *new* screen positions the user never looked at during calibration.
  - *Technical definition:* Predictive performance on unseen targets outside the training set—measured in EyeAssist on 12 unseen interior targets (`x ∈ {0.20, 0.40, 0.60, 0.80}`, `y ∈ {0.22, 0.50, 0.78}`).

- **Golden Test Vectors**
  - *Simple language:* A shared master answer key (`shared/golden_test_vectors.json`) used to prove the Python and Flutter/Dart engines calculate the exact same numbers.
  - *Technical definition:* Deterministic JSON fixture (`schemaVersion: 3`) recording synthetic calibration frames, fitted weights, extracted 6-dim vectors, and 15-frame state/coordinate outputs for automated cross-language regression parity (`1e-5`–`1e-6`).

- **Hysteresis**
  - *Simple language:* Using a stricter rule to *exit* a special state than to *enter* it so the system does not flicker rapidly back and forth.
  - *Technical definition:* Dual-threshold state transition logic—used in EyeAssist both for **blinking** (enter at `blink >= 0.42` / `aspect < 0.58×` baseline; exit only when `blink < 0.25`, `aspect >= 0.85×` baseline, and `|Δbino_v| <= 0.015` across `2 frames / >= 15 ms`) and **posture drift** (enter at `drift >= 1.0` sustained `1500 ms` or `>= 1.6` immediate; exit at `drift < 0.85`).

- **Iris**
  - *Simple language:* The colored ring around the dark pupil of the eye; tracking its center shows which direction the eyeball is pointing.
  - *Technical definition:* Anatomical iris center landmarks `468` (viewer-left / subject-right) and `473` (viewer-right / subject-left) regressed by MediaPipe's 478-point Face Landmarker.

- **Jitter**
  - *Simple language:* Unwanted tiny shaking or trembling of the gaze cursor while your eyes are actually holding still on one dot.
  - *Technical definition:* High-frequency dispersion of predicted gaze around a stationary target centroid, measured in EyeAssist as per-target radial RMS standard deviation (`jitter_std_norm`, `jitter_std_px`: `15.45–27.43 px` at `1080p` in Runs #4–#5).

- **Landmark**
  - *Simple language:* A numbered reference point placed on a specific part of the face (like an eye corner, eyelid, or iris center).
  - *Technical definition:* Normalized 3D keypoint `(x, y, z)` produced by MediaPipe's 478-point facial mesh (EyeAssist uses indices `33, 133, 159, 145, 468` for Eye 1 and `362, 263, 386, 374, 473` for Eye 2).

- **Latency**
  - *Simple language:* The short delay (in milliseconds) between capturing a camera frame and outputting the updated gaze coordinate.
  - *Technical definition:* Per-frame processing duration measured around camera capture + MediaPipe inference + `GazeEngine.process_frame()` (`28.17–28.42 ms` mean, `54.08–56.21 ms` P95 on desktop CPU in Runs #4–#5).

- **MAD Outlier Rejection**
  - *Simple language:* Automatically throwing away the few glitchy frames (like a quick glance away) during calibration before fitting the model.
  - *Technical definition:* Robust per-target filtering using Median Absolute Deviation (`threshold = median(d) + 2.5 × 1.4826 × MAD` on `(bino_u, bino_v)` distances from the target median).

- **Normalized Coordinates**
  - *Simple language:* Screen positions written as fractions from `0.0` to `1.0` (`0.5, 0.5` is always the exact center) so the same math works on any screen size.
  - *Technical definition:* Resolution-independent viewport coordinates `(x, y) ∈ [0.0, 1.0]²` where `(0.0, 0.0)` is top-left and `(1.0, 1.0)` is bottom-right; Flutter maps them via `(gaze.x * width, gaze.y * height)`.

- **One-Euro Filter**
  - *Simple language:* A smart smoothing filter that keeps the cursor very calm when your eyes are still, but immediately speeds up when your eyes jump to a new button.
  - *Technical definition:* Speed-adaptive first-order low-pass filter (Casiez et al., CHI 2012) whose cutoff frequency scales as $f_c = f_{c,\min} + \beta |\hat{\dot{x}}|$ (`min_cutoff = 0.45 Hz`, `beta = 0.35`, `d_cutoff = 1.0 Hz` in EyeAssist).

- **Posture Drift**
  - *Simple language:* When a user leans too far forward, backward, sideways, or turns their head away from where they sat during calibration.
  - *Technical definition:* Jaw-free upper-cranium displacement (`>14%`), inter-ocular scale change (`>28%`), or yaw/roll rotation (`>0.35 rad`) outside the calibrated neutral envelope, triggering `TrackingState.posture_drift`, capping `confidence <= 0.25`, and blocking keyboard selection.

- **Reanchoring (`reanchor`)**
  - *Simple language:* Restarting the smoothing filter gently from the clean spot you were looking at *before* a blink instead of jumping to the first noisy frame after blinking.
  - *Technical definition:* `OneEuroFilter2D.reanchor(x, y, ts - 33)` seeds the internal position filter at `_preBlinkAnchor` and velocity filter at `0.0`, preventing the unfiltered `alpha = 1.0` spike caused by `reset()`.

- **Regression**
  - *Simple language:* A mathematical formula learned from calibration examples that turns continuous eye numbers into continuous screen `(x, y)` positions.
  - *Technical definition:* Supervised continuous-output function estimation mapping $\mathbf{f} \in \mathbb{R}^6 \to (\hat{x}, \hat{y}) \in \mathbb{R}^2$.

- **Regularization**
  - *Simple language:* A mathematical brake that prevents the calibration formula from assigning huge, unstable weights to tiny random noise.
  - *Technical definition:* Adding a penalty term ($\lambda \sum_j m_j w_{j+1}^2$) to the regression objective to trade small bias for major variance reduction and numerical stability.

- **Ridge Regression**
  - *Simple language:* Linear regression with a smooth L2 brake on the weights so small calibration datasets stay stable and accurate on new targets.
  - *Technical definition:* L2-penalized linear least squares solved in closed form via $(X_{\text{aug}}^\top X_{\text{aug}} + M)\hat{\mathbf{w}} = X_{\text{aug}}^\top \mathbf{y}$ with unpenalized intercept, physical scale floors (`FEATURE_MIN_STD`), and differential axis penalties (`PENALTY_MULTIPLIERS_X/Y`).

- **Saccade**
  - *Simple language:* A fast, intentional jump of the eyes from one button or word on the screen to another.
  - *Technical definition:* Rapid ballistic eye movement between fixations; triggers higher derivative $|\hat{\dot{x}}|$ in the One-Euro filter so `beta = 0.35` raises the cutoff frequency for fast tracking.
