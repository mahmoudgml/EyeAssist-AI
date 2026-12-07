# Known Limitations & Next Steps

This document states the current technical, experimental, and operational limitations of the frozen **Phase 1 Gaze Tracking (v3)** subsystem honestly, alongside prioritized next steps that preserve the validated engine.

---

## 1. Current Technical & Experimental Limitations

### A. Accuracy Ceilings of Standard RGB Webcams
- In clean desktop webcam evaluations (Runs #4 and #5, `1920×1080` monitor, `640×480` RGB webcam), unseen-target mean normalized error was **`0.1007` and `0.0922`** (`131.8 px` and `116.6 px`), with P95 error of **`0.1929` and `0.1848`** (`223.4 px` and `211.1 px`).
- This accuracy is suitable for **spacious assistive button grids** (e.g., 4×3, 5×3, or 5×4 tiles paired with Phase 2 AI word prediction), **not** for tiny dense 10-column QWERTY smartphone keys or pixel-precise mouse clicking.

### B. Vertical Estimation Is ~2× Harder Than Horizontal Estimation
- Across Runs #4 and #5, vertical mean error (`0.0871` and `0.0812`) was roughly **2.2× larger** than horizontal mean error (`0.0443` and `0.0322`).
- **Physical reasons:**
  1. Vertical iris travel inside the visible palpebral fissure is physically much smaller than horizontal travel (`std(bino_v) ≈ 0.016–0.019` vs. `std(bino_u) ≈ 0.082–0.087` in Runs #4–#5—roughly `2–4` raw pixels at `640×480`).
  2. Looking downward naturally lowers the upper eyelid, partially occluding the upper iris rim and adding landmark noise.
  3. Because the front camera sits *above* the screen, vertical viewing angle changes asymmetrically from top to bottom of the display.

### C. Limited User & Session Diversity
- All real-world webcam tests (Runs #1–#5 and `blink_trace.csv`) were conducted by **one operator**, on **one Windows 11 laptop webcam**, under **indoor lighting**.
- Runs #4 and #5 provide **two clean reproducibility sessions**—a descriptive baseline, **not** a statistically powered multi-subject clinical study. Accuracy across diverse users (different eye shapes, skin tones, ptosis/drooping eyelids, corrective eyeglasses, bifocals, or strabismus) has not yet been measured.

### D. Calibration & Posture-Envelope Dependency
- The system requires a fresh ~12–15 second 9-point calibration whenever the device mounting position, viewing distance, or screen orientation changes.
- By design, v3 handles small seated posture shifts smoothly and **blocks selection** (`TrackingState.posture_drift`) if the user shifts outside the calibrated envelope (`>14%` frame shift, `>28%` distance scale change, or `>0.35 rad` rotation) rather than risking inaccurate extrapolation.
- Multi-hour seating drift without recalibration degrades accuracy (demonstrated by Run #3's 2-hour `--load-profile` gap).

### E. Environmental & Camera Hardware Sensitivity
- Standard RGB tracking degrades under harsh backlighting (window behind user), very dim rooms, strong eyeglass lens reflections, low-resolution/low-FPS webcams, or handheld camera shake. A **fixed phone/tablet/laptop mount** is strongly recommended for Patient Mode.

### F. Remaining Mobile Integration & Hardware Verification Gaps
- **Flutter SDK checks (`flutter analyze`, `flutter test`, `golden_parity_test.dart`):** **BLOCKED locally** (no Flutter/Dart SDK installed here) and must run on the Flutter developer's workstation.
- **Android & iOS native compilation and physical-device testing:** **PENDING** (Gradle build, CocoaPods resolution of unpinned `MediaPipeTasksVision`, physical front-camera sensor rotation/mirroring, Android GPU-to-CPU fallback, iOS `useGpuDelegate` no-op, iOS one-shot `currentVideoOrientation()`, and 10-minute mobile battery/thermal stability).
- **Example app runner scaffolding:** `flutter_plugin/eye_assist_gaze/example/` needs `flutter create --platforms=android,ios .` plus `face_landmarker.task` and camera permissions before launching on a phone.

### G. Real Virtual-Keyboard Selection Accuracy Is Still Unmeasured
- Phase 1 measured geometric accuracy against **12 isolated unseen point targets**.
- Real **virtual keyboard selection accuracy** (key hit rate, blink/drift false-selection rate, words per minute) depends on rectangular key hit-boxes, inter-key padding, dwell-time duration (`600–1000 ms`), visual feedback, and human pacing—and can only be measured after Flutter keyboard integration.

---

## 2. Recommended Next Steps (Preserving the Frozen v3 Engine)

Do **not** modify the validated v3 engine algorithms until real mobile hardware data justifies any change:

1. **Execute Flutter Static Analysis & Golden Parity Tests (Immediate):** Run `flutter pub get`, `flutter analyze`, and `flutter test` inside `flutter_plugin/eye_assist_gaze/` to confirm zero warnings and `1e-5` Dart-vs-Python numerical parity.
2. **Integrate Patient Mode UI With `MockEyeGazeTracker` First:** Build and test the spacious virtual keyboard grid, dwell-time progress rings, blink pause-without-reset, posture-drift banner, and calibration retry flow without waiting for camera hardware.
3. **Compile & Validate on Physical Android and iOS Devices:** Run the test matrix in [testing_and_evaluation_protocol.md](../testing_and_evaluation_protocol.md) — verifying axis orientation/mirroring first, then 12-point Diagnostic Mode accuracy, jitter, FPS, eyeglasses/dim lighting, and 10-minute thermal stability.
4. **Measure Real Keyboard Dwell Accuracy:** Evaluate actual key hit-rate and false-selection rate on a spacious layout (e.g., 4×3 or 5×3 tiles with taller rows to accommodate higher vertical error).
5. **Proceed to Phase 2 (AI Word Prediction):** Pair Phase 1's spacious gaze keyboard with predictive word completion so patients need far fewer keystrokes per sentence—dramatically multiplying practical communication speed without demanding sub-degree RGB gaze precision.
6. *(Future Optional Enhancement, Post-Validation):* Because `EyeGazeTracker` is a clean abstract interface, an optional **iOS ARKit TrueDepth (`ARFaceAnchor.lookAtPoint`)** backend could later be added for Face ID iPhones/iPads without changing any Flutter Patient Mode UI code.
