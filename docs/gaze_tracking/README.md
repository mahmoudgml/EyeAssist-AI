# EyeAssist — Gaze Tracking Subsystem Documentation (Phase 1, Schema v3)

Welcome to the complete technical documentation and engineering knowledge base for the **EyeAssist Phase 1 Eye-Gaze Tracking & Screen Position Estimation** subsystem.

This documentation preserves **both** how the system works and **why** every architectural, mathematical, and experimental decision was made—so another developer can integrate or maintain the plugin, and the author can confidently explain and defend every detail before a graduation project supervisor and examination committee.

> [!IMPORTANT]
> **Truthfulness & Evidence Boundary:** Every algorithm, configuration parameter, file reference, and metric in these documents is verified directly against the frozen v3 source code and preserved `reports/` artifacts. Throughout this documentation, we explicitly distinguish:
> - **Implemented & Verified (Python / Desktop Webcam):** Automated `pytest` suite (`36/36`), `ruff` lint (`0` errors), synthetic/recorded trace replay (`blink_trace.csv`, `golden_test_vectors.json`), and real Windows webcam evaluations (Runs #1–#5).
> - **Implemented & Code-Audited (Unverified Execution Locally):** Dart engine mirror, Flutter public API, Dart tests (`flutter analyze` / `flutter test` **BLOCKED** locally because no Flutter/Dart SDK is installed on this host), Android Kotlin bridge, and iOS Swift bridge.
> - **Pending / Not Yet Measured:** Android/iOS builds, physical mobile device testing, and real Patient Mode virtual-keyboard dwell selection accuracy.

---

## Purpose of the Gaze Tracking Subsystem

The Gaze Tracking subsystem transforms live front RGB camera video into a continuous, privacy-preserving, **100% local on-device** stream of normalized screen coordinates:

```json
{
  "x": 0.65,
  "y": 0.32,
  "confidence": 0.91,
  "timestamp": 1765000000
}
```

Combined with explicit operational health states (`TrackingState`) and a strict selection-safety rule (`state.isSafeForSelection && confidence >= 0.60`), it enables hands-free cursor control for people with severe motor disabilities while keeping the virtual keyboard UI, dwell-time timers, and sentence builder cleanly separated in the Flutter Patient Mode application.

---

## Recommended Reading Order

### For Graduation Project Supervisor / Defense Preparation
1. **[PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)** — The assistive problem, system role, privacy rationale, and gaze estimation vs. keyboard selection.
2. **[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md)** — End-to-end signal pipeline, Mermaid diagrams, and Python vs. Dart vs. Native responsibilities.
3. **[ENGINEERING_DECISIONS.md](ENGINEERING_DECISIONS.md)** — Engineering decision record ("Why MediaPipe?", "Why Ridge?", "Why 6 binocular features?", "Why One-Euro?").
4. **[ALGORITHMS_AND_IMPLEMENTATION.md](ALGORITHMS_AND_IMPLEMENTATION.md)** — Deep technical & mathematical explanation of every pipeline component and exact v3 parameters.
5. **[EXPERIMENT_HISTORY.md](EXPERIMENT_HISTORY.md)** — Chronological evidence across Runs #1–#5, including failures discovered and fixed.
6. **[VALIDATION_STATUS.md](VALIDATION_STATUS.md)** & **[KNOWN_LIMITATIONS_AND_NEXT_STEPS.md](KNOWN_LIMITATIONS_AND_NEXT_STEPS.md)** — Honest accounting of verified vs. pending work and physical limits.
7. **[PRESENTATION_AND_VIVA_GUIDE.md](PRESENTATION_AND_VIVA_GUIDE.md)** — Structured verbal script, contribution breakdown, "Why" Q&A, and tough examiner questions.

### For the Flutter Developer Integrating the Plugin
1. **[../FLUTTER_TEAM_NEXT_STEPS.md](../FLUTTER_TEAM_NEXT_STEPS.md)** — Practical, ordered step-by-step integration checklist (start with `MockEyeGazeTracker`, then switch to `MediaPipeEyeGazeTracker`).
2. **[FLUTTER_INTEGRATION.md](FLUTTER_INTEGRATION.md)** — Complete public Dart API contract, asset placement, camera permissions, and dwell-timer rules.
3. **[FAILURE_HANDLING_AND_TRACKING_STATES.md](FAILURE_HANDLING_AND_TRACKING_STATES.md)** — Exact behavior during blinking, face loss, re-entry, occlusion, posture drift, and runtime errors.
4. **[VALIDATION_STATUS.md](VALIDATION_STATUS.md)** — Immediate verification commands (`flutter analyze`, `flutter test`, physical Android/iOS checks).

---

## Complete Document Index

| # | Document | Summary |
| :---: | :--- | :--- |
| 1 | **[README.md](README.md)** | This central documentation index and navigation guide. |
| 2 | **[PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)** | Assistive problem statement, goals, Patient Mode role, local processing rationale, and gaze vs. keyboard selection boundary. |
| 3 | **[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md)** | Complete pipeline architecture from camera to normalized screen coordinates, Mermaid diagrams, and Python/Dart/Native split. |
| 4 | **[SOURCE_CODE_MAP.md](SOURCE_CODE_MAP.md)** | File-by-file and function-level map of production code, Python prototype, native bridges, tests, and diagnostic tooling. |
| 5 | **[ALGORITHMS_AND_IMPLEMENTATION.md](ALGORITHMS_AND_IMPLEMENTATION.md)** | Deep dive into all 12 core algorithms, exact equations, v3 parameter values, failure modes, and code/test references. |
| 6 | **[ENGINEERING_DECISIONS.md](ENGINEERING_DECISIONS.md)** | Engineering Decision Record (ADR-style) defending all 13 major design choices, alternatives, trade-offs, and evidence. |
| 7 | **[CALIBRATION_AND_EVALUATION.md](CALIBRATION_AND_EVALUATION.md)** | Calibration protocol, LOGO-CV vs. unseen-target evaluation, error/jitter/FPS/latency metrics, and metric interpretation limits. |
| 8 | **[EXPERIMENT_HISTORY.md](EXPERIMENT_HISTORY.md)** | Chronological engineering history of Runs #1–#5, exact metrics table, blink trace forensics, and reproducibility findings. |
| 9 | **[FAILURE_HANDLING_AND_TRACKING_STATES.md](FAILURE_HANDLING_AND_TRACKING_STATES.md)** | Complete specification and state diagram for all 8 `TrackingState` values, edge cases, and recovery rules. |
| 10 | **[FLUTTER_INTEGRATION.md](FLUTTER_INTEGRATION.md)** | Public Flutter/Dart contract, barrel export audit, Android/iOS model & permission setup, dwell guard, and integration risks. |
| 11 | **[VALIDATION_STATUS.md](VALIDATION_STATUS.md)** | Strict honesty validation matrix separating verified Python/webcam checks from code-audited Dart/native and pending hardware checks. |
| 12 | **[KNOWN_LIMITATIONS_AND_NEXT_STEPS.md](KNOWN_LIMITATIONS_AND_NEXT_STEPS.md)** | Accuracy, vertical-gaze, session, hardware, and mobile limitations plus prioritized next steps without destabilizing v3. |
| 13 | **[GLOSSARY.md](GLOSSARY.md)** | Plain-language + formal technical definitions for 25+ core eye-tracking, ML, and signal-processing terms. |
| 14 | **[PRESENTATION_AND_VIVA_GUIDE.md](PRESENTATION_AND_VIVA_GUIDE.md)** | Defense script, technical contribution boundary, standard "Why" Q&A, and tough examiner questions with honest answers. |
| — | **[../FLUTTER_TEAM_NEXT_STEPS.md](../FLUTTER_TEAM_NEXT_STEPS.md)** | Ordered operational runbook for the Flutter developer to integrate, test, and validate the plugin on Android & iOS. |

---

## Where to Find Source Code, Tests, and Experiment Artifacts

| Artifact Category | Repository Path | Verification Status |
| :--- | :--- | :--- |
| **Python v3 Reference Engine** | `python_prototype/eye_assist_gaze/` | Implemented & Verified (`36/36` `pytest`, `0` `ruff` errors) |
| **Python Prototype & Tooling Scripts** | `python_prototype/scripts/` (`run_webcam_prototype.py`, `diagnose_blink.py`, `export_golden_vectors.py`) | Implemented & Verified on Windows 11 webcam |
| **Python Automated Test Suite** | `python_prototype/tests/` (9 test modules, 36 tests) | Passed (`36/36`) |
| **Flutter Plugin & Dart v3 Engine** | `flutter_plugin/eye_assist_gaze/lib/` | Implemented & Code-Audited (`flutter analyze`/`test` BLOCKED locally) |
| **Android Native Bridge (Kotlin)** | `flutter_plugin/eye_assist_gaze/android/` | Implemented & Code-Audited (Gradle & device test PENDING) |
| **iOS Native Bridge (Swift)** | `flutter_plugin/eye_assist_gaze/ios/` | Implemented & Code-Audited (Xcode/Pods & device test PENDING) |
| **Flutter Example / Diagnostic Harness** | `flutter_plugin/eye_assist_gaze/example/` | Implemented (Dart source); needs `flutter create --platforms=android,ios .` |
| **Dart Unit & Golden Parity Tests** | `flutter_plugin/eye_assist_gaze/test/` | Code-Audited (BLOCKED locally — no Flutter SDK) |
| **Shared Python ↔ Dart Golden Vectors** | `shared/golden_test_vectors.json` (`schemaVersion: 3`) | Verified on Python; pending Dart execution |
| **Local MediaPipe Model Asset** | `models/face_landmarker.task` (`3,758,596` bytes) | Verified locally on Python webcam |
| **Preserved Experiment Artifacts (Runs #1–#5)** | `reports/run1_baseline/` through `reports/run5_reproducibility/` and summary `.md` reports | Preserved unmodified (Windows 11 webcam, single user) |
| **Earlier Phase 1 Handoff Summaries** | `docs/PHASE1_HANDOFF.md`, `docs/PHASE1_VALIDATION_STATUS.md`, `docs/flutter_integration_guide.md`, `docs/testing_and_evaluation_protocol.md` | Superseded/complemented by this full `docs/gaze_tracking/` suite |
