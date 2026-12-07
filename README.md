# EyeAssist AI — Gaze Tracking (Phase 1) & Bilingual Word Prediction (Phase 2)

Modular, 100% local AI subsystems for the **EyeAssist** assistive communication (AAC) system:
- **Phase 1 (Eye-Gaze Tracking — On-Device Flutter Plugin + Python v3 Reference):** Google MediaPipe Face Landmarker + 6-feature binocular v3 engine, scale-floored Ridge calibration, One-Euro filter (`0.45 Hz / 0.35`), blink-onset freeze (`2-frame / 15 ms` recovery), jaw-free `posture_drift` safety, and 3-frame face re-entry settling.
- **Phase 2 (Bilingual AAC Word Prediction — Local Python Engine + FastAPI REST Service):** Hybrid `openai-community/gpt2` (English) + `aubmindlab/aragpt2-base` (Arabic) + curated MSA/multi-dialect AAC lexicon + isolated per-patient SQLite personalization + graceful no-model fallback.

---

## Consolidated Master Documentation (`docs/`) — Start Here

- **[docs/AI_MASTER_GUIDE.md](docs/AI_MASTER_GUIDE.md)** — **Single Master Entry Point** (complete AI architecture, module boundaries, data flow, and Flutter / `.NET` / DevOps responsibilities).
- **[docs/GAZE_TRACKING_COMPLETE_GUIDE.md](docs/GAZE_TRACKING_COMPLETE_GUIDE.md)** — Complete Phase 1 technical guide & Flutter plugin contract.
- **[docs/WORD_PREDICTION_COMPLETE_GUIDE.md](docs/WORD_PREDICTION_COMPLETE_GUIDE.md)** — Complete Phase 2 technical guide, models, FastAPI endpoints, and fallback.
- **[docs/CONFIGURATION_AND_JSON_REFERENCE.md](docs/CONFIGURATION_AND_JSON_REFERENCE.md)** — Complete inventory of all 23 JSON files, configs, and environment variables.
- **[docs/AI_TESTING_AND_BENCHMARK_REPORT.md](docs/AI_TESTING_AND_BENCHMARK_REPORT.md)** — Consolidated Phase 1 (`36/36`) & Phase 2 (`15/15`) test results and benchmarks.
- **[docs/AI_LOCAL_SETUP_AND_INTEGRATION.md](docs/AI_LOCAL_SETUP_AND_INTEGRATION.md)** — Exact local setup, run commands, API smoke tests, and team integration guides.

---

## Complete Gaze Tracking Documentation Suite (`docs/gaze_tracking/`)

- **[docs/gaze_tracking/README.md](docs/gaze_tracking/README.md)** — Central documentation index & recommended reading order.
- **[docs/gaze_tracking/PROJECT_OVERVIEW.md](docs/gaze_tracking/PROJECT_OVERVIEW.md)** — Assistive problem, goals, Patient Mode role, local privacy rationale, and gaze vs. keyboard selection.
- **[docs/gaze_tracking/SYSTEM_ARCHITECTURE.md](docs/gaze_tracking/SYSTEM_ARCHITECTURE.md)** & **[SOURCE_CODE_MAP.md](docs/gaze_tracking/SOURCE_CODE_MAP.md)** — Full camera-to-screen pipeline, Mermaid diagrams, and file/function-level source map.
- **[docs/gaze_tracking/ALGORITHMS_AND_IMPLEMENTATION.md](docs/gaze_tracking/ALGORITHMS_AND_IMPLEMENTATION.md)** — Deep technical & mathematical explanation of all 12 core v3 algorithms and parameters.
- **[docs/gaze_tracking/ENGINEERING_DECISIONS.md](docs/gaze_tracking/ENGINEERING_DECISIONS.md)** — Architectural Decision Record defending every major technical choice and trade-off.
- **[docs/gaze_tracking/CALIBRATION_AND_EVALUATION.md](docs/gaze_tracking/CALIBRATION_AND_EVALUATION.md)** & **[EXPERIMENT_HISTORY.md](docs/gaze_tracking/EXPERIMENT_HISTORY.md)** — Calibration workflow, metric definitions, and chronological Runs #1–#5 evidence.
- **[docs/gaze_tracking/FAILURE_HANDLING_AND_TRACKING_STATES.md](docs/gaze_tracking/FAILURE_HANDLING_AND_TRACKING_STATES.md)** — State diagram and safety rules for blinking, face loss, re-entry, occlusion, posture drift, and errors.
- **[docs/gaze_tracking/FLUTTER_INTEGRATION.md](docs/gaze_tracking/FLUTTER_INTEGRATION.md)** & **[docs/FLUTTER_TEAM_NEXT_STEPS.md](docs/FLUTTER_TEAM_NEXT_STEPS.md)** — Public Flutter API contract, asset/permission setup, and ordered integration runbook.
- **[docs/gaze_tracking/VALIDATION_STATUS.md](docs/gaze_tracking/VALIDATION_STATUS.md)** & **[KNOWN_LIMITATIONS_AND_NEXT_STEPS.md](docs/gaze_tracking/KNOWN_LIMITATIONS_AND_NEXT_STEPS.md)** — Honest verification matrix and physical/mobile limitations.
- **[docs/gaze_tracking/GLOSSARY.md](docs/gaze_tracking/GLOSSARY.md)** & **[PRESENTATION_AND_VIVA_GUIDE.md](docs/gaze_tracking/PRESENTATION_AND_VIVA_GUIDE.md)** — Technical glossary, defense script, contribution boundary, and examiner Q&A.

### Earlier Phase 1 Quick-Reference Handoff Docs

- **[docs/PHASE1_HANDOFF.md](docs/PHASE1_HANDOFF.md)** — Concise Phase 1 handoff summary.
- **[docs/PHASE1_VALIDATION_STATUS.md](docs/PHASE1_VALIDATION_STATUS.md)** — Concise validation summary.
- **[docs/flutter_integration_guide.md](docs/flutter_integration_guide.md)** — Quick setup & Dart usage snippets.
- **[docs/testing_and_evaluation_protocol.md](docs/testing_and_evaluation_protocol.md)** — Physical mobile device test matrix & v3 tuning reference.

---

## Phase 2: Bilingual AAC Word Prediction (`word_prediction/` & `docs/word_prediction/`)

Independent, 100% local **Arabic (MSA + multi-dialect) & English** context-aware prefix completion, next-word prediction, and isolated per-patient personalization engine + FastAPI REST service.

- **[word_prediction/README.md](word_prediction/README.md)** — Package setup, offline model downloader, environment variables, Docker usage, and third-party license/attribution notices.
- **[docs/word_prediction/INITIAL_ARCHITECTURE_AUDIT.md](docs/word_prediction/INITIAL_ARCHITECTURE_AUDIT.md)** — Initial repository audit and Patient Mode text-input architecture analysis.
- **[docs/word_prediction/CANDIDATE_EVALUATION_AND_RECOMMENDATION.md](docs/word_prediction/CANDIDATE_EVALUATION_AND_RECOMMENDATION.md)** — Open-source candidate survey (engines, lexicons, and pretrained causal LMs).
- **[docs/word_prediction/JAIS_REMOTE_CODE_AUDIT.md](docs/word_prediction/JAIS_REMOTE_CODE_AUDIT.md)** — Static AST & compatibility security audit of `inceptionai/jais-family-590m` (excluded unexecuted).
- **[docs/word_prediction/BENCHMARK_AND_SELECTION_REPORT.md](docs/word_prediction/BENCHMARK_AND_SELECTION_REPORT.md)** — Empirical benchmark results across 6 candidates (`H4_dual_gpt2_aragpt2` selected: `80.83%` `Recall@4`, `103.8 ms` P50 CPU latency, `0` cross-user leaks).
- **[docs/word_prediction/API_AND_INTEGRATION_GUIDE.md](docs/word_prediction/API_AND_INTEGRATION_GUIDE.md)** — OpenAPI reference, Flutter (`Dart`) client + LAN/`adb reverse` physical-phone networking, `.NET` (`C#`) `HttpClient` integration, and DevOps Docker handoff.
- **[docs/word_prediction/PROGRESS_REPORT.md](docs/word_prediction/PROGRESS_REPORT.md)** — Stage-by-stage verification and reproducible benchmark commands.

---

## Repository Structure

```text
.
├── python_prototype/                  # Validated Python v3 reference engine & webcam prototype
│   ├── eye_assist_gaze/               # 6-feature binocular engine, Ridge calibrator, One-Euro filter, blink/drift safety
│   ├── scripts/
│   │   ├── run_webcam_prototype.py    # Live calibration, tracking, and clean 12-point unseen-target evaluation
│   │   ├── diagnose_blink.py          # Read-only per-frame blink trace logger
│   │   └── export_golden_vectors.py   # Exports shared/golden_test_vectors.json (schemaVersion: 3)
│   └── tests/                         # Automated pytest suite (36 tests)
├── flutter_plugin/eye_assist_gaze/    # Reusable Flutter plugin (Android Kotlin + iOS Swift + Shared Dart v3 engine)
│   ├── lib/                           # EyeGazeTracker API, MediaPipeEyeGazeTracker, MockEyeGazeTracker, Dart v3 engine
│   ├── android/                       # CameraX + MediaPipe Tasks Vision bridge
│   ├── ios/                           # AVFoundation + MediaPipeTasksVision bridge
│   ├── example/                       # Developer harness separating Normal Live Mode from optional Diagnostic Mode
│   └── test/                          # Dart unit tests + Python<->Dart v3 golden parity test
├── shared/
│   └── golden_test_vectors.json       # Deterministic v3 parity vectors shared between Python and Dart
└── reports/                           # Preserved Run #1–#5 webcam calibration profiles, eval reports & comparisons
```

---

## Quick Start — AI Developer (Python 3.12 Environment)

```powershell
# Activate existing Python 3.12 virtual environment
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

# Run lint & all 36 automated tests
ruff check python_prototype
pytest python_prototype\tests -v

# Run live webcam prototype
python python_prototype\scripts\run_webcam_prototype.py --camera-index 0 --fullscreen
```

---

## Public Gaze Output Contract (`GazePoint.toJson()`)

```json
{
  "x": 0.65,
  "y": 0.32,
  "confidence": 0.91,
  "timestamp": 1765000000
}
```
