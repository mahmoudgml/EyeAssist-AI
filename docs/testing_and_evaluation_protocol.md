# EyeAssist Phase 1 — Physical-Device Testing & Diagnostic Evaluation Protocol (v3)

> [!IMPORTANT]
> Desktop webcam validation (Runs #1–#5) does **not** substitute for physical mobile hardware testing. Record all smartphone/tablet measurements honestly using this protocol, and see [PHASE1_VALIDATION_STATUS.md](PHASE1_VALIDATION_STATUS.md) for current verification status.

---

## 1. Validated v3 Evaluation Protocol Rules

When running 12-point unseen-target diagnostic evaluations (in `python_prototype/scripts/run_webcam_prototype.py` or Diagnostic Mode in `flutter_plugin/eye_assist_gaze/example/`):

1. **Same-session calibration first:** Complete an interleaved 9-point calibration in normal mounted/seated posture.
2. **900 ms pre-capture settling window:** Allow 900 ms after each target jump so visual search, eye saccade, and `OneEuroFilter2D(minCutoff=0.45, beta=0.35)` finish converging before recording accuracy/jitter samples.
3. **Hide live gaze cursor during measurement:** Keep only the solid target dot visible during the 850 ms capture window to prevent peripheral cursor-chasing artifacts.
4. **Distinguish point proximity from keyboard accuracy:** Any radial `diagnosticHitRadiusNorm` hit-rate reported in Diagnostic Mode measures geometric proximity to isolated point targets only — **actual virtual keyboard accuracy must be tested separately with real rectangular key layouts and dwell-time selection**.

---

## 2. Mobile Physical-Device Test Matrix (Pending Execution on Android & iOS)

| Test Scenario | Device & Orientation | Calibration Grid | CV Error | Unseen Norm Error (Mean / Med / P95) | X / Y Norm Error | Fixation Jitter (px) | FPS / Latency | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Baseline — indoor even lighting, mounted, no glasses | _TBD_ | 9-point | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | Verify mirror/rotation axes first |
| Quick recalibration — 5-point | _TBD_ | 5-point | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | |
| Natural blinking & talking without recalibration | _TBD_ | 9-point | — | — | — | _TBD_ | _TBD_ | Confirm zero post-blink downward jump |
| Posture shift → `posture_drift` → return recovery | _TBD_ | 9-point | — | — | — | — | — | Confirm `isSafeForSelection == false` |
| Face loss (cover camera) → re-entry recovery | _TBD_ | 9-point | — | — | — | — | — | Confirm 3-frame border settle |
| Eyeglasses & dim indoor lighting | _TBD_ | 9-point | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | |
| 10-minute continuous session (thermal & FPS) | _TBD_ | 9-point | — | Drift over 10 min: _TBD_ | — | — | Start/End FPS: _TBD_ | Compare GPU vs CPU delegate |

---

## 3. v3 Parameter Tuning Reference (Only If Needed After Measuring on Target Hardware)

- **Cursor jittery during stationary dwell?** Lower `smoothingMinCutoff` slightly from `0.45` → `0.35`.
- **Cursor sluggish on fast eye jumps?** Increase `smoothingBeta` from `0.35` → `0.45`–`0.50`.
- **False blink freezes on users with naturally narrow eyes?** Increase `blinkThreshold` (`0.42` → `0.48`) or lower `minEyeAspectRatio` (`0.11` → `0.08`).
- **Thermal throttling on older phones?** Reduce `targetFps` (`30` → `20`) and compare `useGpuDelegate: true` vs `false`.
