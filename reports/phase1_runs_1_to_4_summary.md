# EyeAssist Phase 1 — Complete Real-World Webcam Benchmark Progression (Runs #1 – #4)

## Hardware & Test Environment
- **OS & Runtime:** Windows 11 (`10.0.26300`), Python `3.12.13`, MediaPipe `1.3.0`, OpenCV `5.1.0`
- **Camera & Display:** Standard built-in RGB webcam (`cameraIndex: 0`, `640×480` @ 30 FPS), `1920×1080` native fullscreen display
- **Evaluation Grid:** 12 unseen screen targets (`4×3` grid distinct from the 9-point calibration grid)

---

## Side-by-Side Quantitative Results (Runs #1 – #4)

> **Pixel scale note:** Run #1 recorded pixels on a logical `1280×720` canvas stretched to fullscreen (`1920×1080`), whereas Runs #2–#4 used native `1920×1080`. Run #1 pixels are shown equalized (`×1.5`) to `1920×1080` alongside raw values in parentheses.

| Metric | Run #1 (`v1` Baseline) | Run #2 (`v2` Head-Invariant) | Run #3 (`v3` + 2h Gap / Old Eval) | **Run #4 (`v3` + Clean Same-Session Eval)** | Total Improvement (Run #1 → #4) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Calibration Schema** | `v1` (18 features) | `v2` (14 features) | `v3` (6 binocular features) | **`v3` (6 binocular features)** | `18 → 6` non-collinear features |
| **Calibration LOGO-CV Error** | `0.0488` *(row-drift leak)* | `0.1117` (`X=.044, Y=.100`) | `0.0809` (`X=.036, Y=.070`) | **`0.0870` (`X=.028, Y=.079`)** | Honest interleaved CV |
| **Cal → Eval Session Gap** | `6.5 min` (same session) | `41.8 min` (same session) | `125.2 min` (`--load-profile`) | **Immediate (same session)** | Controlled |
| **Eval Pre-Capture Settle** | `450 ms` (cursor visible) | `450 ms` (cursor visible) | `450 ms` (cursor visible) | **`900 ms` (cursor hidden)** | Arrival-glide artifact eliminated |
| **Normalized Mean Error** | `0.4779` (47.8%) | `0.1692` (16.9%) | `0.1980` (19.8%) | **`0.1007` (10.1%)** | **-78.9% error (~4.7× better)** |
| **Normalized Median Error** | `0.4843` (48.4%) | `0.1575` (15.7%) | `0.2085` (20.8%) | **`0.0925` (9.2%)** | **-80.9% error (~5.2× better)** |
| **Normalized P95 Error** | `0.8034` (80.3%) | `0.3289` (32.9%) | `0.2975` (29.8%) | **`0.1929` (19.3%)** | **-76.0% error (~4.2× better)** |
| **Horizontal Error (`meanX`)** | `0.1330` (13.3%) | `0.0758` (7.6%) | `0.0989` (9.9%) | **`0.0443` (4.4%)** | **-66.7% error (~3.0× better)** |
| **Vertical Error (`meanY`)** | `0.4360` (43.6%) | `0.1319` (13.2%) | `0.1625` (16.2%) | **`0.0871` (8.7%)** | **-80.0% error (~5.0× better)** |
| **Pixel Mean Error (`1080p`)** | `582.8 px` *(388.6 @ 720p)* | `231.15 px` | `272.32 px` | **`131.77 px`** | **-77.4% (-451 px)** |
| **Pixel Median Error (`1080p`)** | `571.9 px` *(381.3 @ 720p)* | `215.12 px` | `313.27 px` | **`121.03 px`** | **-78.8% (-451 px)** |
| **Pixel P95 Error (`1080p`)** | `919.0 px` *(612.7 @ 720p)* | `485.02 px` | `370.22 px` | **`223.42 px`** | **-75.7% (-696 px)** |
| **Stationary Fixation Jitter** | — | — | `126.73 px` *(glide artifact)* | **`27.43 px` (`0.0216` norm)** | **`2.16%` radial dwell stability** |
| **Sustained FPS** | `19.22` *(capture-only ratio)* | `19.48` *(capture-only ratio)* | `19.48` *(capture-only ratio)* | **`29.99 FPS`** | Full 30 Hz camera rate |
| **Mean / P95 Latency** | `30.96` / `58.98 ms` | `27.90` / `52.54 ms` | `27.93` / `51.97 ms` | **`28.17` / `54.08 ms`** | Real-time (< 30 ms mean) |

---

## Preserved Artifact Inventory
- `reports/run1_baseline/calibration_profile_run1.json` & `webcam_eval_report_run1.json`
- `reports/run2_improved/calibration_profile_run2.json` & `webcam_eval_report_run2.json`
- `reports/run3_jitter/calibration_profile_run3.json`, `webcam_eval_report_run3.json`, & `blink_trace.csv`
- `reports/run4_clean_eval/calibration_profile_run4.json` & `webcam_eval_report_run4.json`
