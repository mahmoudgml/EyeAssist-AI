# `eye_assist_gaze`

Modular, on-device Flutter eye-gaze tracking plugin for **EyeAssist** (Phase 1).

- **Native Android:** Kotlin + CameraX + MediaPipe Tasks Vision (`FaceLandmarker`)
- **Native iOS:** Swift + AVFoundation + `MediaPipeTasksVision`
- **Shared Dart Engine (`schemaVersion = 3`):** 6-dim binocular visibility-weighted local eye-frame features, MAD outlier filtering, differential-penalty Leave-One-Target-Group-Out Ridge Regression calibration, One-Euro adaptive smoothing (`reanchor` post-blink recovery), blink freeze/hysteresis gating, jaw-free posture-drift safety cap, and composite confidence scoring.
- **Emulator Support:** Drop-in `MockEyeGazeTracker` for keyboard UI development without a live camera.

For architecture, integration contract, setup instructions, and current validation status, see:
- [../../docs/PHASE1_HANDOFF.md](../../docs/PHASE1_HANDOFF.md)
- [../../docs/PHASE1_VALIDATION_STATUS.md](../../docs/PHASE1_VALIDATION_STATUS.md)
- [../../docs/flutter_integration_guide.md](../../docs/flutter_integration_guide.md)
