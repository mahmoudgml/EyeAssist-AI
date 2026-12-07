# Experiment History — Chronological Technical Record (Runs #1 – #5)

This document preserves the complete experimental evolution of the EyeAssist Phase 1 Gaze Tracking engine across all five real-world desktop webcam evaluation runs and the forensic blink-trace study.

> [!IMPORTANT]
> **Scope of Experimental Evidence:** All five runs were executed on a **Windows 11 laptop (`10.0.26300`, Python `3.12.13`, MediaPipe `1.3.0`, OpenCV `5.1.0`, built-in `640×480` RGB front webcam, `1920×1080` monitor)** by a single operator. All raw calibration profiles and JSON evaluation reports remain preserved unmodified in `reports/`. No Android or iOS physical-device runs have been executed yet.

---

## Master Quantitative Comparison Table (Runs #1 – #5)

> **Resolution note:** Run #1 rendered a logical `1280×720` canvas stretched to fullscreen (`1920×1080`), so its raw JSON pixel errors (`388.55 / 381.25 / 612.68 px`) are `1.5×` smaller in pixel units than Runs #2–#5 (which queried native `1920×1080`). Equalized `1080p` values (`×1.5`) are shown alongside raw values for Run #1.

| Metric | Run #1 (`v1` Baseline) | Run #2 (`v2` Head-Invariant) | Run #3 (`v3` + 2h Gap / Old Eval) | Run #4 (`v3` + Clean Eval #1) | Run #5 (`v3` + Clean Eval #2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Preserved Artifacts** | `reports/run1_baseline/` | `reports/run2_improved/` | `reports/run3_jitter/` | `reports/run4_clean_eval/` | `reports/run5_reproducibility/` |
| **Profile Schema & Features** | `v1` (18 features) | `v2` (14 features) | `v3` (6 binocular) | `v3` (6 binocular) | `v3` (6 binocular) |
| **One-Euro `(minCutoff, beta)`** | `(1.0, 0.05)` | `(1.0, 0.05)` | `(0.45, 0.35)` | `(0.45, 0.35)` | `(0.45, 0.35)` |
| **Cal Grid Ordering** | Monotonic rows | Interleaved 9-pt | Interleaved 9-pt | Interleaved 9-pt | Interleaved 9-pt |
| **Calibration LOGO-CV Error** | `0.0488` *(drift leak)* | `0.1117` | `0.0809` | `0.0870` | `0.1233` |
| **Selected `lambdaX` / `lambdaY`** | `10.0` / `0.5` | `2.5` / `1.0` | `5.0` / `10.0` | `0.1` / `1.0` | `5.0` / `2.5` |
| **Cal → Eval Session Gap** | `6.5 min` (same session) | `41.8 min` (same session) | `125.2 min` (`--load-profile`) | Immediate (same session) | Immediate (same session) |
| **Eval Settle / Live Cursor** | `450 ms` / visible | `450 ms` / visible | `450 ms` / visible | **`900 ms` / hidden** | **`900 ms` / hidden** |
| **Targets Evaluated** | `12` | `12` | `12` | `12` | `12` |
| **Normalized Mean Error** | `0.4779` | `0.1692` | `0.1980` | **`0.1007`** | **`0.0922`** |
| **Normalized Median Error** | `0.4843` | `0.1575` | `0.2085` | **`0.0925`** | **`0.0710`** |
| **Normalized P95 Error** | `0.8034` | `0.3289` | `0.2975` | **`0.1929`** | **`0.1848`** |
| **Horizontal Error (`meanX`)** | `0.1330` | `0.0758` | `0.0989` | **`0.0443`** | **`0.0322`** |
| **Vertical Error (`meanY`)** | `0.4360` | `0.1319` | `0.1625` | **`0.0871`** | **`0.0812`** |
| **Pixel Mean (`1920×1080`)** | `582.8 px` *(388.55 @ 720p)* | `231.15 px` | `272.32 px` | **`131.77 px`** | **`116.56 px`** |
| **Pixel Median (`1920×1080`)** | `571.9 px` *(381.25 @ 720p)* | `215.12 px` | `313.27 px` | **`121.03 px`** | **`111.81 px`** |
| **Pixel P95 (`1920×1080`)** | `919.0 px` *(612.68 @ 720p)* | `485.02 px` | `370.22 px` | **`223.42 px`** | **`211.08 px`** |
| **Stationary Fixation Jitter** | Not measured | Not measured | `126.73 px` (`0.0896`)* | **`27.43 px` (`0.0216`)** | **`15.45 px` (`0.0130`)** |
| **Reported Eval FPS** | `19.22`** | `19.48`** | `19.48`** | **`29.99`** | **`29.98`** |
| **Mean / P95 Latency (ms)** | `30.96` / `58.98` | `27.90` / `52.54` | `27.93` / `51.97` | **`28.17` / `54.08`** | **`28.42` / `56.21`** |

*\*Run #3's `126.73 px` jitter was diagnosed as a measurement artifact of the `450 ms` settle window + visible green cursor + 2-hour session gap, not steady fixation jitter.*  
*\*\*Runs #1–#3 divided only capture-window frames by total (settle + capture) elapsed time, artificially reporting `~19.5 FPS` when the live camera ran at `~29–30 FPS`. Fixed in Run #4.*

---

## Run #1 — Baseline Prototype (`v1`)

- **Initial Hypothesis:** Establish a working 18-feature head-pose-aware baseline (`eye1/2/mean` iris ratios, 4 blendshapes, `head_yaw/pitch/roll`, `face_center_x/y`, `inter_ocular_dist`) with isotropic Ridge regression and `OneEuroFilter2D(1.0, 0.05)`.
- **Artifacts:** [calibration_profile_run1.json](../../reports/run1_baseline/calibration_profile_run1.json), [webcam_eval_report_run1.json](../../reports/run1_baseline/webcam_eval_report_run1.json).
- **Results:** Deceptively low calibration CV (`0.0488`), but real unseen-target accuracy failed severely: **Mean `0.4779` (`meanX=0.1330`, `meanY=0.4360`)**, P95 `0.8034`, `388.55 px` @ `720p` (`582.8 px` @ `1080p`).
- **Observed Issues & Root-Cause Diagnosis:**
  1. **Stationary-head standardization blowup:** During calibration the user stayed mostly still (`std(face_center_y) = 0.0180`, `std(inter_ocular_dist) = 0.00117`), while a monotonic top-to-bottom calibration grid allowed tiny posture settling to correlate with $Y$. Ridge assigned `weightsY[face_center_y] = +0.2476` (a **`+13.8×`** raw vertical slope!) and `weightsY[head_pitch] = +0.0770` + `weightsY[head_yaw] = +0.1766`.
  2. **Talking broke vertical gaze:** Jaw motion shifted MediaPipe's `head_pitch`, dragging the cursor off-target vertically.
  3. **Walk-away & posture shifts failed silently:** `GazeEngine` kept emitting `state = tracking` even when `~44%` off vertically.
- **Why Run #2 Was Necessary:** The v1 feature space and calibration protocol were fundamentally vulnerable to stationary-head overfitting and jaw/posture shifts.

---

## Run #2 — Head-Invariant Geometry, Jaw-Free Features & Safety Gates (`v2`)

- **Code / Config Changes (`v1` → `v2`):**
  - Replaced raw iris/face-position features with **14 jaw-free local eye-corner orthonormal features** (removing `face_center_x/y`, `inter_ocular_dist`, and jaw-coupled `head_pitch` from regression).
  - Switched calibration grid to **interleaved non-monotonic 9-point order** (`standard_calibration_grid(9)`).
  - Added `FEATURE_MIN_STD` physical standard-deviation floors (`0.25 rad` on head angles) and differential Ridge penalty multipliers.
  - Added jaw-free **`POSTURE_DRIFT`** detection (`confidence <= 0.25` cap + auto-recovery) and **3-frame face re-entry settling**.
  - Added native Windows fullscreen resolution detection (`1920×1080` in `run_webcam_prototype.py`).
  - Mirrored all changes to Dart (`schemaVersion = 2`) and updated unit/golden tests.
- **What Remained Unchanged:** Individual left + right + mean eye features were still included simultaneously; One-Euro stayed `(min_cutoff=1.0, beta=0.05)`; eval harness stayed `450 ms` settle with visible cursor.
- **Artifacts:** [calibration_profile_run2.json](../../reports/run2_improved/calibration_profile_run2.json), [webcam_eval_report_run2.json](../../reports/run2_improved/webcam_eval_report_run2.json), [run1_vs_run2_comparison.md](../../reports/run1_vs_run2_comparison.md).
- **Results:**
  - Unseen normalized mean error dropped **-64.6%** (`0.4779` → **`0.1692`**), median dropped **-67.5%** (`0.4843` → **`0.1575`**), vertical error dropped **-69.7%** (`0.4360` → **`0.1319`**), P95 dropped to `0.3289` (`485.02 px`).
  - Qualitative live tests **passed** for talking without recalibration, walk-away/camera-cover recovery, and safe `posture_drift` warning + auto-recovery.
- **Observed Issue:** Noticeable **cursor jitter during stationary fixation**. Inspection of `calibration_profile_run2.json` revealed severe left-vs-right multicollinearity: `weightsY[eye1_v] = -0.2155` (`-7.61` unstandardized) vs. `weightsY[eye2_v] = +0.3253` (`+17.03` unstandardized), multiplying independent per-eye MediaPipe jitter by `~2.8×`.
- **Why Run #3 Was Necessary:** Eliminate left/right collinearity and reduce fixation jitter without sacrificing saccade speed.

---

## Run #3 — Binocular Fusion (`v3`), Velocity-Adaptive Filter & Forensic Blink Pipeline

- **Code / Config Changes (`v2` → `v3`):**
  - Replaced the 14 redundant eye features with **6 visibility/openness-weighted binocular features** (`[bino_u, bino_v, bino_bs_h, bino_bs_v, head_yaw, upper_face_roll]`, `CURRENT_PROFILE_VERSION = 3`) in `feature_engineering.py/.dart` and `ridge_calibrator.py/.dart`.
  - Updated differential Ridge penalties (`PENALTY_MULTIPLIERS_X/Y`, including `1000×` on `head_yaw → Y`).
  - Tuned One-Euro filter to `min_cutoff = 0.45 Hz`, `beta = 0.35` (steadier fixation + faster saccades).
  - Added fixation jitter metrics (`jitter_std_norm`, `jitter_std_px`) to `evaluation.py` and `run_webcam_prototype.py`.
- **Forensic Blink Sub-Study (Within Run #3 Cycle):**
  - During live webcam testing after v3 calibration, blinking caused a severe **downward cursor jump** (`emit_y = 1.000`).
  - Built read-only [diagnose_blink.py](../../python_prototype/scripts/diagnose_blink.py) and captured [blink_trace.csv](../../reports/run3_jitter/blink_trace.csv) (`156` real frames across 4 natural blinks).
  - Root cause proved from CSV: premature blink exit (`aspect < 0.85 × baseline`) + raw `OneEuroFilter2D.reset()` let the first partially occluded post-blink frame pass unfiltered (`alpha = 1.0`).
  - Fix implemented in `models.py`, `confidence.py`, `one_euro_filter.py`, `engine.py` (and mirrored identically to Dart + `golden_test_vectors.json` v3): 3-rule onset detection + `_pre_blink_anchor` rollback + adaptive `0.85×` aspect reopening gate + `OneEuroFilter2D.reanchor()` + `blink_recovery_frames = 2`, `blink_recovery_min_ms = 15`.
  - **Verified on all 4 real blinks in `blink_trace.csv` (`test_blink_pipeline.py`):** max emitted Y dropped from `1.000` to `0.0011`, and mean reopen-to-tracking latency dropped from `73.3 ms` (initial 3-frame/60 ms prototype) to **`32.0 ms`** (1 frame at 30 FPS).
- **Run #3 Unseen-Target Evaluation Results & Confound Diagnosis:**
  - Artifacts: [calibration_profile_run3.json](../../reports/run3_jitter/calibration_profile_run3.json) (CV = `0.0809`), [webcam_eval_report_run3.json](../../reports/run3_jitter/webcam_eval_report_run3.json).
  - P95 improved (`0.3289` → `0.2975`, `485 px` → `370 px`), **but** mean (`0.1980`), median (`0.2085`), and fixation jitter (`126.73 px`) looked worse than Run #2!
  - **Diagnostic Investigation Before Touching Model:** Profile inspection showed Run #3's weights were clean and non-collinear, and Run #3's calibration CV was the best yet (`0.0809`). Three **protocol confounds** explained the discrepancy:
    1. **125.2-minute session gap (`--load-profile`):** The profile was calibrated 2 hours earlier before blink debugging, introducing natural seating/lighting drift.
    2. **`450 ms` settle window too short for `min_cutoff = 0.45 Hz`:** The cursor was still mid-glide when the `850 ms` sampling window opened, inflating both error and measured "jitter" (`126.73 px` arrival glide).
    3. **Visible live green cursor during evaluation:** Seeing an offset green ring caused involuntary peripheral cursor-chasing instead of steady dot fixation.
    4. **FPS calculation bug:** `run_webcam_prototype.py` only incremented `eval_frames` during capture, not settle, dividing ~65% of frames by 100% of elapsed time (`19.48 FPS`).
- **Why Run #4 Was Necessary:** Isolate evaluation-harness & session-gap effects **without modifying a single line of the v3 gaze engine**.

---

## Run #4 — Clean Same-Session Evaluation Harness (Frozen `v3` Engine)

- **Exact Changes (Harness Only — Zero Engine Changes):**
  - Updated **only** `python_prototype/scripts/run_webcam_prototype.py`:
    1. Increased unseen-target pre-capture settle window from `450 ms` → **`900 ms`**.
    2. **Hid the live green gaze cursor** during the 12-point evaluation (keeping only the solid target dot visible).
    3. Reused a **pre-allocated NumPy canvas buffer** (`canvas.fill(0)`).
    4. Counted all processed frames across settle + capture for accurate `meanFps`.
  - **Completely unchanged:** `feature_engineering.py`, `ridge_calibrator.py`, `one_euro_filter.py`, `confidence.py`, `engine.py`, `models.py`, and all Dart/native files.
- **Protocol:** Fresh v3 9-point calibration (`248` valid samples, CV `0.0870`) immediately followed by 12-point unseen-target evaluation in the same session.
- **Artifacts:** [calibration_profile_run4.json](../../reports/run4_clean_eval/calibration_profile_run4.json), [webcam_eval_report_run4.json](../../reports/run4_clean_eval/webcam_eval_report_run4.json), [phase1_runs_1_to_4_summary.md](../../reports/phase1_runs_1_to_4_summary.md).
- **Results:**
  - **Normalized Mean Error:** `0.1007` (`10.07%`), **Median:** `0.0925` (`9.25%`), **P95:** `0.1929` (`19.29%`).
  - **Axis Breakdown:** `meanX = 0.0443` (`4.43%`), `meanY = 0.0871` (`8.71%`).
  - **Pixel Error (`1080p`):** Mean `131.77 px`, Median `121.03 px`, P95 `223.42 px`.
  - **Stationary Fixation Jitter:** Dropped from `126.73 px` (glide artifact) → **`27.43 px` (`0.0216` norm)**.
  - **Runtime:** **`29.99 FPS`**, mean latency `28.17 ms`, P95 latency `54.08 ms`.
- **Lesson Learned:** Proved the Run #3 regression was caused by evaluation protocol confounds and the 2-hour session gap—**not** a v3 model defect.
- **Why Run #5 Was Necessary:** Confirm that Run #4 was not a one-off lucky session by repeating the exact fresh calibration + evaluation independently.

---

## Run #5 — Independent Reproducibility Verification (Frozen `v3` Engine + Frozen Harness)

- **Exact Changes:** **None.** Identical v3 engine, identical clean evaluation harness (`900 ms` settle, hidden cursor, pre-allocated canvas), preceded by `ruff check` (`0` errors) and `pytest` (`36/36` passed).
- **Protocol:** Independent fresh 9-point calibration (`248` valid samples, CV `0.1233`) immediately followed by 12-point unseen-target evaluation.
- **Artifacts:** [calibration_profile_run5.json](../../reports/run5_reproducibility/calibration_profile_run5.json), [webcam_eval_report_run5.json](../../reports/run5_reproducibility/webcam_eval_report_run5.json), [run4_vs_run5_reproducibility.md](../../reports/run4_vs_run5_reproducibility.md).
- **Results:**
  - **Normalized Mean Error:** **`0.0922`** (`-0.0084` vs. Run #4), **Median:** **`0.0710`**, **P95:** **`0.1848`**.
  - **Axis Breakdown:** `meanX = 0.0322` (`3.22%`), `meanY = 0.0812` (`8.12%`).
  - **Pixel Error (`1080p`):** Mean `116.56 px`, Median `111.81 px`, P95 `211.08 px`.
  - **Stationary Fixation Jitter:** **`15.45 px` (`0.0130` norm)**.
  - **Runtime:** **`29.98 FPS`**, mean latency `28.42 ms`, P95 latency `56.21 ms`.
- **Reproducibility Assessment & Limitations:**
  - **Descriptive Two-Run Summary (not a statistical guarantee):** Mean norm error `0.0964` (`0.0922–0.1007`), P95 `0.1888` (`0.1848–0.1929`), `meanX = 0.0383`, `meanY = 0.0841`, pixel mean `124.17 px`, jitter `21.44 px` (`15.45–27.43 px`), `29.99 FPS`, `28.30 ms` mean latency.
  - Fitted net 1-std eye gains matched closely across independent sessions (horizontal net gain `+0.328` in both Run #4 and Run #5; vertical net gain `+0.301` vs. `+0.290`).
  - **Reproducibility Limitation:** Only **2 sessions**, **1 user**, **1 laptop webcam**, and **12 interior point targets** were tested. Multi-user, eyeglasses, lighting variation, and physical Android/iOS mobile reproducibility remain pending.
