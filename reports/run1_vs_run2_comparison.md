# EyeAssist Phase 1 — Real-World Webcam Comparison: Run #1 (v1) vs. Run #2 (v2)

## Test Conditions
- **OS & Runtime:** Windows 11 (`10.0.26300`), Python `3.12.13`, MediaPipe `1.3.0`, OpenCV `5.1.0`
- **Hardware:** Built-in front RGB webcam (`cameraIndex: 0`, `640×480` capture), `1920×1080` native fullscreen display
- **Protocol:** 9-point calibration → live gaze movement, blinking, talking, posture shifts, and camera occlusion/walk-away **without recalibrating** → 12-point unseen-target evaluation

## Saved Artifacts
- **Run #1 (Baseline v1):**
  - `reports/run1_baseline/calibration_profile_run1.json`
  - `reports/run1_baseline/webcam_eval_report_run1.json`
- **Run #2 (Improved v2):**
  - `reports/run2_improved/calibration_profile_run2.json`
  - `reports/run2_improved/webcam_eval_report_run2.json`

## Side-by-Side Quantitative Results

> **Resolution note:** Run #1 used a logical `1280×720` canvas stretched to fullscreen (`1920×1080`), whereas Run #2 queried the true `1920×1080` physical monitor resolution (`1.5×` larger in both axes). Both raw reported pixels and equalized `1920×1080` physical monitor pixels are shown below for an exact apples-to-apples comparison.

| Metric | Run #1 (Baseline v1) | Run #2 (Improved v2) | Relative Change |
| :--- | :---: | :---: | :---: |
| **Unseen Targets Evaluated** | 12 | 12 | — |
| **Normalized Mean Error** | `0.4779` (47.8%) | **`0.1692` (16.9%)** | **-64.6% error** (~2.8× better) |
| **Normalized Median Error** | `0.4843` (48.4%) | **`0.1575` (15.7%)** | **-67.5% error** (~3.1× better) |
| **Normalized P95 Error** | `0.8034` (80.3%) | **`0.3289` (32.9%)** | **-59.1% error** (~2.4× better) |
| **Horizontal Mean Error (`meanX`)** | `0.1330` (13.3%) | **`0.0758` (7.6%)** | **-43.0% error** |
| **Vertical Mean Error (`meanY`)** | `0.4360` (43.6%) | **`0.1319` (13.2%)** | **-69.7% error** (~3.3× better) |
| **Pixel Error @ True `1920×1080` (Mean / Med / P95)** | `582.8 / 571.9 / 919.0 px` *(rescaled ×1.5)* | **`231.2 / 215.1 / 485.0 px`** | **-60.3% / -62.4% / -47.2%** |
| **Pixel Error @ `1280×720` Scale (Mean / Med / P95)** | `388.6 / 381.3 / 612.7 px` *(raw v1 JSON)* | **`154.1 / 143.4 / 323.3 px`** *(scaled ÷1.5)* | **-60.3% / -62.4% / -47.2%** |
| **Mean Evaluation FPS** | `19.22 FPS` | **`19.48 FPS`** (`~28.8` live) | `+1.4%` |
| **Mean Frame Latency** | `30.96 ms` | **`27.90 ms`** | **-9.9% latency** |
| **P95 Frame Latency** | `58.98 ms` | **`52.54 ms`** | **-10.9% latency** |

## Qualitative & Behavioral Comparison

| Real-World Scenario | Run #1 (v1) | Run #2 (v2) |
| :--- | :--- | :--- |
| **Post-talking accuracy (no recalibration)** | Failed — jaw motion perturbed `head_pitch` (`+9.0×` slope), causing large vertical drift | **Passed** — slight 2–3 cm movement while actively speaking; stayed on target area |
| **Walking away / covering camera & returning** | Degraded — unreset filter + `13.8×` `face_center_y` slope broke accuracy on return | **Passed** — recovered cleanly to accurate tracking without recalibration |
| **Large head / posture shift** | Silent failure — reported `state=tracking` while pointing ~44% off vertically | **Safe warning** — entered `posture_drift` (`conf <= 0.25`, blocking selections) and cleared automatically upon returning to position |
| **Steady fixation stability** | Moderate jitter | **Noticeable cursor jitter** during stationary fixation (candidate for binocular feature averaging + lower `smoothing_min_cutoff`) |
