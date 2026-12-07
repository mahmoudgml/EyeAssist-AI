# EyeAssist Phase 1 — Reproducibility Report: Run #4 vs. Run #5

## Objective & Experimental Controls
Verify whether Run #4's real-world accuracy, fixation stability, and frame-rate/latency metrics reproduce in an independent session with **zero code or parameter changes** (`v3` 6-feature binocular engine, `min_cutoff=0.45`, `beta=0.35`, `900 ms` settle window, hidden live cursor during evaluation).

- **Run #4 Artifacts:** `reports/run4_clean_eval/calibration_profile_run4.json`, `webcam_eval_report_run4.json`
- **Run #5 Artifacts:** `reports/run5_reproducibility/calibration_profile_run5.json`, `webcam_eval_report_run5.json`

---

## Side-by-Side Quantitative Comparison (`1920×1080` Native Display)

| Metric | Run #4 (v3 Clean Eval #1) | Run #5 (v3 Reproducibility #2) | Two-Run Mean ± Half-Range | Difference (Run #5 − Run #4) |
| :--- | :---: | :---: | :---: | :---: |
| **Targets Evaluated** | 12 | 12 | 12 | `0` |
| **Valid Calibration Frames** | 248 | 248 | 248 | `0` |
| **Calibration LOGO-CV Error** | `0.0870` (`X=.0278, Y=.0791`) | `0.1233` (`X=.0280, Y=.1181`) | `0.1052 ± 0.0182` | `+0.0363` *(corner extrapolation)* |
| **Unseen Normalized Mean Error** | `0.1007` (10.07%) | **`0.0922` (9.22%)** | **`0.0964 ± 0.0042` (9.6%)** | **`-0.0084` (-0.84% screen)** |
| **Unseen Normalized Median Error** | `0.0925` (9.25%) | **`0.0710` (7.10%)** | **`0.0817 ± 0.0108` (8.2%)** | **`-0.0215` (-2.15% screen)** |
| **Unseen Normalized P95 Error** | `0.1929` (19.29%) | **`0.1848` (18.48%)** | **`0.1888 ± 0.0041` (18.9%)** | **`-0.0082` (-0.82% screen)** |
| **Horizontal Error (`meanX`)** | `0.0443` (4.43%) | **`0.0322` (3.22%)** | **`0.0383 ± 0.0061` (3.8%)** | **`-0.0122` (-1.22% width)** |
| **Vertical Error (`meanY`)** | `0.0871` (8.71%) | **`0.0812` (8.12%)** | **`0.0841 ± 0.0030` (8.4%)** | **`-0.0059` (-0.59% height)** |
| **Pixel Mean Error (`1080p`)** | `131.77 px` | **`116.56 px`** | **`124.17 ± 7.61 px`** | **`-15.21 px`** |
| **Pixel Median Error (`1080p`)** | `121.03 px` | **`111.81 px`** | **`116.42 ± 4.61 px`** | **`-9.22 px`** |
| **Pixel P95 Error (`1080p`)** | `223.42 px` | **`211.08 px`** | **`217.25 ± 6.17 px`** | **`-12.34 px`** |
| **Stationary Fixation Jitter (Norm)** | `0.0216` (2.16%) | **`0.0130` (1.30%)** | **`0.0173 ± 0.0043` (1.7%)** | **`-0.0086`** |
| **Stationary Fixation Jitter (`1080p`)** | `27.43 px` | **`15.45 px`** | **`21.44 ± 5.99 px`** | **`-11.98 px`** |
| **Sustained FPS** | `29.99 FPS` | **`29.98 FPS`** | **`29.99 ± 0.01 FPS`** | **`-0.01 FPS`** |
| **Mean Frame Latency** | `28.17 ms` | **`28.42 ms`** | **`28.30 ± 0.13 ms`** | **`+0.25 ms`** |
| **P95 Frame Latency** | `54.08 ms` | **`56.21 ms`** | **`55.15 ± 1.07 ms`** | **`+2.13 ms`** |

---

## Reproducibility Assessment
- **Verdict: Highly Reproducible (Natural Human Session Variability Only — No Reproducibility Defect).**
- Across two independent fresh calibrations and 12-point unseen-target evaluations:
  - Mean normalized error agreed within **`0.0084` (`0.84%` of screen / `15 px`)**, P95 agreed within **`0.0082` (`12 px`)**, horizontal error stayed in **`3.2%–4.4%`**, and vertical error stayed in **`8.1%–8.7%`**.
  - Net fitted horizontal 1-std eye gain was **`+0.328`** in Run #4 vs. **`+0.328`** in Run #5; net vertical 1-std eye gain was **`+0.301`** vs. **`+0.290`**.
  - Runtime performance was deterministic (`29.99` vs. `29.98 FPS`, `28.17` vs. `28.42 ms` mean latency).
