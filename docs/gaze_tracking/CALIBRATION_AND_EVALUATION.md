# Calibration & Evaluation — Protocols, Metrics & Interpretation

This document explains how per-user calibration works, how unseen-target accuracy and runtime performance are measured, and what each metric does—and does **not**—tell us.

---

## 1. Why Calibration Is Required

MediaPipe outputs eye landmarks in **camera image space** (`[0, 1] × [0, 1]` of the front camera frame), whereas EyeAssist needs gaze coordinates in **screen viewport space** (`[0, 1] × [0, 1]` of the display). The mapping between them depends on:
- **Camera-to-screen geometry:** Camera offset above or beside the screen, screen size, aspect ratio, and mounting tilt.
- **Viewing distance & posture:** How far and at what height the user sits relative to the device.
- **Individual ocular anatomy:** Inter-pupillary distance, eyelid aperture shape, and the physiological offset between visual and optical axes (*angle kappa*).

Without calibration, `GazeEngine` falls back to a rough heuristic (`x = clamp(bino_u)`, `y = clamp(0.5 + 2.5 * bino_v)`, `state = uncalibrated`, `confidence <= 0.40`), which cannot safely drive a virtual keyboard.

---

## 2. Calibration Workflow & Nine-Point Setup

### Standard Interleaved 9-Point Grid
Defined identically in [mock_source.py](../../python_prototype/eye_assist_gaze/mock_source.py#L163-L174) and [example/lib/main.dart](../../flutter_plugin/eye_assist_gaze/example/lib/main.dart#L69-L79):

| Order | Normalized `(x, y)` | Screen Region | Why This Ordering Matters |
| :---: | :---: | :--- | :--- |
| 1 | `(0.50, 0.50)` | Center | Establishes neutral baseline first |
| 2 | `(0.10, 0.12)` | Top-left | Alternates extremes so slow posture settling over time cannot correlate with screen $Y$ |
| 3 | `(0.90, 0.88)` | Bottom-right | Opposite diagonal jump |
| 4 | `(0.90, 0.12)` | Top-right | Upper corner |
| 5 | `(0.10, 0.88)` | Bottom-left | Lower corner |
| 6 | `(0.50, 0.12)` | Top-center | Upper mid-edge |
| 7 | `(0.50, 0.88)` | Bottom-center | Lower mid-edge |
| 8 | `(0.10, 0.50)` | Middle-left | Left mid-edge |
| 9 | `(0.90, 0.50)` | Middle-right | Right mid-edge |

*(A 5-point quick grid—center + 4 corners—is also defined in `standard_calibration_grid(5)` for quick recalibration; `RidgeCalibrator.fit()` enforces a strict minimum of **4 distinct valid target groups**.)*

### Settling, Capture & Filtering Parameters

| Parameter | Python Webcam Prototype (`run_webcam_prototype.py`) | Flutter `EyeGazeTracker` Default (`MediaPipeEyeGazeTracker`) | Purpose |
| :--- | :---: | :---: | :--- |
| **Pre-capture settle duration** | `450 ms` | `350 ms` (`settleDuration`) | Lets user shift gaze onto the new dot before sampling begins |
| **Capture duration per target** | `1000 ms` (`1500 ms` optional comfort dot) | `1000 ms` (`captureDuration`) | Collects ~`25–30` frames per dot at `30 FPS` |
| **Minimum valid frames per target** | Logged per target; target skipped if `0` | `8` (`minValidFrames`, returns `bool`) | Signals UI whether a target point needs retry (e.g., user blinked throughout) |
| **Frame validity gates** | `faceDetected`, `blink < 0.42`, `eyeW >= 0.012`, `aspect >= 0.11` | `faceDetected`, `blink < 0.42`, `eyeW >= 0.012`, `aspect >= 0.11` | Excludes closed-eye, occluded, and no-face frames before regression |
| **Per-target outlier filter** | MAD on `(bino_u, bino_v)`, `2.5 × 1.4826 × MAD`, keeps `>= 3` | Identical (`_filterTargetOutliersMad`) | Removes late saccade arrivals or micro-glances within each target |
| **Typical total valid samples (9 pts)** | `248` valid samples (Runs #4 & #5) | ~`180–260` at `30 FPS` | ~`27` cleaned frames per target |

### Calibration Acceptance Criteria (`CalibrationReport`)
After fitting, `RidgeCalibrator.fit()` returns a `CalibrationReport`:
- **`acceptable_cv_error = 0.14`** (14% normalized Leave-One-Target-Group-Out Euclidean error).
- `isAcceptable = (meanNormalizedError <= 0.14)`.
- If `isAcceptable == false`, `warningMessage` advises recalibrating with steadier focus and better frontal lighting.

---

## 3. Calibration Cross-Validation vs. Unseen-Target Evaluation

Understanding the difference between these two evaluations is critical for defending the experimental results:

| Aspect | Calibration LOGO-CV (`CalibrationReport`) | Unseen-Target Evaluation (`EvaluationSummary`) |
| :--- | :--- | :--- |
| **Targets Used** | The **9 calibration targets** themselves (`x ∈ {0.10, 0.50, 0.90}`, `y ∈ {0.12, 0.50, 0.88}`), holding out one target group at a time. | **12 completely unseen interior targets** (`4×3` grid: `x ∈ {0.20, 0.40, 0.60, 0.80}`, `y ∈ {0.22, 0.50, 0.78}`). |
| **Extrapolation vs. Interpolation** | Holding out a **corner** (`0.10, 0.12`) forces the model to *extrapolate* outside the remaining training hull—so LOGO-CV can actually look slightly *worse* than interior unseen targets (observed in Run #5: CV `0.1233` vs. unseen mean `0.0922`). | All 12 unseen targets lie **inside** the calibrated `[0.10..0.90] × [0.12..0.88]` interior (where a virtual keyboard lives). |
| **Real-Time Pipeline Tested?** | Tests **Ridge calibration math only** (no One-Euro filter, no live blinks, no post-calibration time drift). | Tests the **entire live pipeline** (MediaPipe + features + Ridge + One-Euro + confidence + human fixation) after calibration completes. |
| **What It Measures** | Internal calibration fit quality & regularization ($\lambda_x, \lambda_y$) selection. | Real-world generalization accuracy, fixation jitter, sustained FPS, and frame latency. |

> [!WARNING]
> **Lesson from Run #1:** Low calibration CV error alone does **not** prove good real-world accuracy! In Run #1, monotonic target ordering allowed time-correlated head settling to leak into calibration, giving a deceptive CV error of `0.0488` while real unseen-target error exploded to `0.4779`. Interleaved ordering + unseen-target testing caught this failure.

---

## 4. Clean Unseen-Target Evaluation Protocol (Runs #4 & #5)

Defined in [run_webcam_prototype.py](../../python_prototype/scripts/run_webcam_prototype.py#L179-L280) and mirrored in Diagnostic Mode in [example/lib/main.dart](../../flutter_plugin/eye_assist_gaze/example/lib/main.dart#L247-L340):

1. **Same-session fresh calibration:** Run 9-point calibration immediately before evaluation (avoiding multi-hour posture/lighting shifts between calibration and testing).
2. **12 unseen interior targets (`evaluate_unseen_grid_points()`):** 4 columns × 3 rows (`x ∈ {0.20, 0.40, 0.60, 0.80}`, `y ∈ {0.22, 0.50, 0.78}`).
3. **`900 ms` pre-capture settling window:** Gives the human eye time to locate the new dot and lets `OneEuroFilter2D(minCutoff=0.45, beta=0.35)` finish converging before accuracy or jitter samples are recorded (increased from `450 ms` after Run #3 showed arrival-glide contamination).
4. **Live gaze cursor hidden during sampling:** Only the solid target dot is displayed during the `850 ms` sampling window so the user fixates on the true target rather than chasing an offset green ring.
5. **High-confidence tracking filter:** Records frames where `state == TRACKING` and `confidence >= 0.50`, computes per-target centroid $(\bar{x}_i, \bar{y}_i)$ and radial standard deviation around $(\bar{x}_i, \bar{y}_i)$, and aggregates across all 12 targets via [evaluation.py](../../python_prototype/eye_assist_gaze/evaluation.py).

---

## 5. Exact Metric Definitions — What Each Tells Us (and Does NOT Tell Us)

For each unseen target $i \in \{1,\dots,N\}$ with ground-truth $(x_i^*, y_i^*)$ and mean predicted fixation $(\bar{x}_i, \bar{y}_i)$ over $K_i$ samples $\{(x_{i,k}, y_{i,k})\}$ on a display of resolution $W \times H$ pixels:

| Metric | Exact Formula | What It Tells Us | What It Does **NOT** Tell Us |
| :--- | :--- | :--- | :--- |
| **Normalized Horizontal Error (`meanX`)** | $\frac{1}{N}\sum_i |\bar{x}_i - x_i^*|$ | Average horizontal accuracy as a fraction of screen width (`0.038` = `3.8%` of width). | Does not reveal worst-case outliers or vertical accuracy. |
| **Normalized Vertical Error (`meanY`)** | $\frac{1}{N}\sum_i |\bar{y}_i - y_i^*|$ | Average vertical accuracy as a fraction of screen height (`0.084` = `8.4%` of height). | Does not specify whether error is systematic bias vs. random noise per region. |
| **Normalized Euclidean Error (`mean`, `median`, `P95`)** | $e_i = \sqrt{(\bar{x}_i - x_i^*)^2 + (\bar{y}_i - y_i^*)^2}$ (mean, 50th, linear-interpolated 95th percentile) | Combined 2D screen-space accuracy; `P95` exposes worst-case edge/corner degradation. | **Does NOT equal "10% of screen width"** (since $x$ is normalized by $W$ and $y$ by $H$, which differ on 16:9 screens!). Also does **not** measure keyboard hit rate. |
| **Pixel Error (`mean`, `median`, `P95`)** | $p_i = \sqrt{((\bar{x}_i - x_i^*)W)^2 + ((\bar{y}_i - y_i^*)H)^2}$ | Actual display pixel distance on the tested monitor (e.g., `1920×1080`). | Cannot be compared across different resolutions (e.g., `720p` vs. `1080p` vs. smartphone) without accounting for physical screen size (cm) and viewing distance. |
| **Stationary Fixation Jitter (`meanJitterNorm`, `meanJitterPx`)** | $\text{jit}_i = \sqrt{\frac{1}{K_i}\sum_{k=1}^{K_i}\!\left[(x_{i,k}-\bar{x}_i)^2 + (y_{i,k}-\bar{y}_i)^2\right]}$ (and pixel-scaled equivalent) | How steady the cursor stays *during* a dwell fixation once settled (`15.5–27.4 px` in Runs #4–#5). | Measures **precision (steadiness)**, not accuracy (bias)—a cursor can have tiny jitter while sitting 100 px off-center. |
| **Sustained FPS (`meanFps`)** | Total frames processed across settle + capture ÷ total evaluation elapsed seconds | Real-time throughput of the full camera + MediaPipe + engine loop (`~29.99 FPS` in Runs #4–#5). | Desktop CPU FPS does not predict mobile phone FPS or 10-minute thermal throttling. |
| **Frame Latency (`meanLatencyMs`, `p95LatencyMs`)** | Per-frame `perf_counter()` duration of `source.read_frame() + engine.process_frame()` | Processing responsiveness per frame (`~28 ms` mean, `~55 ms` P95 on desktop CPU). | Does not include OS display-compositor/screen-refresh latency or mobile GPU delegate overhead. |
| **Diagnostic Radial Proximity (`diagnosticHitRadiusNorm`, Dart Diagnostic Mode only)** | Fraction of point targets with $e_i \le r$ (optional, `null` by default in [evaluation_metrics.dart](../../flutter_plugin/eye_assist_gaze/lib/src/engine/evaluation_metrics.dart)) | Convenience check of how many point targets fell inside a chosen circular tolerance $r$. | **NOT virtual keyboard selection accuracy**, which depends on rectangular key hit-boxes, spacing, dwell timers, and human error recovery. |
