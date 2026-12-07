# EyeAssist AI — Documentation Index

Central navigation hub for all EyeAssist AI documentation (Phase 1: Gaze Tracking + Phase 2: Bilingual AAC Word Prediction).

---

## 1. Core Guides (Recommended Starting Point)

| Document | Purpose |
| :--- | :--- |
| [AI_MASTER_GUIDE.md](AI_MASTER_GUIDE.md) | End-to-end AI architecture, module boundaries, data flow, and team responsibilities. |
| [GAZE_TRACKING_COMPLETE_GUIDE.md](GAZE_TRACKING_COMPLETE_GUIDE.md) | Complete Phase 1 technical guide: MediaPipe, 6-feature v3 engine, calibration, and Flutter plugin contract. |
| [WORD_PREDICTION_COMPLETE_GUIDE.md](WORD_PREDICTION_COMPLETE_GUIDE.md) | Complete Phase 2 technical guide: `gpt2` + `aragpt2-base`, Arabic/English/mixed handling, personalization, and FastAPI. |
| [WORD_PREDICTION_ACCEPTED_BASELINE.md](WORD_PREDICTION_ACCEPTED_BASELINE.md) | Frozen Phase 2 `H4` baseline specification, exact `extra="forbid"` schemas, and latency boundaries. |
| [AI_LOCAL_SETUP_AND_INTEGRATION.md](AI_LOCAL_SETUP_AND_INTEGRATION.md) | Local installation, startup commands, API smoke tests, Flutter / `.NET` / DevOps integration, and troubleshooting. |
| [AI_TESTING_AND_BENCHMARK_REPORT.md](AI_TESTING_AND_BENCHMARK_REPORT.md) | Consolidated Phase 1 (`36/36`) & Phase 2 (`15/15`) test results, benchmarks, and pending external validation. |
| [CONFIGURATION_AND_JSON_REFERENCE.md](CONFIGURATION_AND_JSON_REFERENCE.md) | Inventory of all JSON files, build configs, and environment variables. |

---

## 2. Deep-Dive Technical References

- **Phase 1 — Gaze Tracking Deep-Dive & Viva Suite (`14` docs):**
  - [gaze_tracking/README.md](gaze_tracking/README.md) — Index to [PROJECT_OVERVIEW.md](gaze_tracking/PROJECT_OVERVIEW.md), [SYSTEM_ARCHITECTURE.md](gaze_tracking/SYSTEM_ARCHITECTURE.md), [SOURCE_CODE_MAP.md](gaze_tracking/SOURCE_CODE_MAP.md), [ALGORITHMS_AND_IMPLEMENTATION.md](gaze_tracking/ALGORITHMS_AND_IMPLEMENTATION.md), [ENGINEERING_DECISIONS.md](gaze_tracking/ENGINEERING_DECISIONS.md), [CALIBRATION_AND_EVALUATION.md](gaze_tracking/CALIBRATION_AND_EVALUATION.md), [EXPERIMENT_HISTORY.md](gaze_tracking/EXPERIMENT_HISTORY.md), [FAILURE_HANDLING_AND_TRACKING_STATES.md](gaze_tracking/FAILURE_HANDLING_AND_TRACKING_STATES.md), [FLUTTER_INTEGRATION.md](gaze_tracking/FLUTTER_INTEGRATION.md), [VALIDATION_STATUS.md](gaze_tracking/VALIDATION_STATUS.md), [KNOWN_LIMITATIONS_AND_NEXT_STEPS.md](gaze_tracking/KNOWN_LIMITATIONS_AND_NEXT_STEPS.md), [GLOSSARY.md](gaze_tracking/GLOSSARY.md), and [PRESENTATION_AND_VIVA_GUIDE.md](gaze_tracking/PRESENTATION_AND_VIVA_GUIDE.md).
  - [FLUTTER_TEAM_NEXT_STEPS.md](FLUTTER_TEAM_NEXT_STEPS.md) — Ordered Flutter team integration runbook for Phase 1.
- **Phase 2 — Word Prediction Integration & Benchmarks:**
  - [word_prediction/API_AND_INTEGRATION_GUIDE.md](word_prediction/API_AND_INTEGRATION_GUIDE.md) — Full OpenAPI contract, ready-to-use Dart & C# (`.NET 8`) clients, and Docker Compose sizing.
  - [word_prediction/BENCHMARK_AND_SELECTION_REPORT.md](word_prediction/BENCHMARK_AND_SELECTION_REPORT.md) — Full 6-candidate benchmark tables, per-slice analysis, and licensing matrix.
  - [../word_prediction/README.md](../word_prediction/README.md) — Package-level setup, environment variables, and third-party license/attribution notices.

---

## 3. Historical & Audit Archive (Preserved Evidence)

- **Repository & Security Audits:**
  - [FINAL_REPOSITORY_READINESS_AUDIT.md](FINAL_REPOSITORY_READINESS_AUDIT.md) — Pre-push GitHub & team-handoff readiness audit.
  - [word_prediction/JAIS_REMOTE_CODE_AUDIT.md](word_prediction/JAIS_REMOTE_CODE_AUDIT.md) — Static AST & compatibility audit of `inceptionai/jais-family-590m` (excluded unexecuted).
- **Phase 2 Investigation & Progress History:**
  - [word_prediction/INITIAL_ARCHITECTURE_AUDIT.md](word_prediction/INITIAL_ARCHITECTURE_AUDIT.md)
  - [word_prediction/CANDIDATE_EVALUATION_AND_RECOMMENDATION.md](word_prediction/CANDIDATE_EVALUATION_AND_RECOMMENDATION.md)
  - [word_prediction/PROGRESS_REPORT.md](word_prediction/PROGRESS_REPORT.md)
- **Early Phase 1 Handoff & Protocol Docs:**
  - [PHASE1_HANDOFF.md](PHASE1_HANDOFF.md)
  - [PHASE1_VALIDATION_STATUS.md](PHASE1_VALIDATION_STATUS.md)
  - [flutter_integration_guide.md](flutter_integration_guide.md)
  - [testing_and_evaluation_protocol.md](testing_and_evaluation_protocol.md)
