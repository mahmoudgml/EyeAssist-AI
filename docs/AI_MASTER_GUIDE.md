# EyeAssist AI — Master Architecture & Technical Guide

**Repository Scope:** EyeAssist AI Subsystems (Phase 1: Eye-Gaze Tracking + Phase 2: Bilingual AAC Word Prediction)  
**Last Audited:** 2026-12-07  
**Deployment Scope:** 100% Local Execution (On-Device Flutter Plugin + Local FastAPI Service — **no cloud deployment exists**)

---

## 1. Documentation Hub (Single Entry Point)

This document is the central entry point for the entire EyeAssist AI codebase. Use the table below to navigate directly to each consolidated technical reference:

| Guide | Purpose & Audience |
| :--- | :--- |
| **[AI_MASTER_GUIDE.md](AI_MASTER_GUIDE.md)** *(this file)* | End-to-end AI architecture, module boundaries, data flow, and Flutter / `.NET` / DevOps responsibilities. |
| **[GAZE_TRACKING_COMPLETE_GUIDE.md](GAZE_TRACKING_COMPLETE_GUIDE.md)** | Complete Phase 1 technical reference: MediaPipe, 6-feature binocular v3 engine, Ridge calibration, One-Euro filter, blink/drift safety, Python↔Dart parity, and Flutter plugin contract. |
| **[WORD_PREDICTION_COMPLETE_GUIDE.md](WORD_PREDICTION_COMPLETE_GUIDE.md)** | Complete Phase 2 technical reference: `gpt2` + `aragpt2-base` hybrid engine, tokenization, Arabic/English/mixed handling, AAC lexicon, isolated SQLite personalization, FastAPI REST API, and offline fallback. |
| **[CONFIGURATION_AND_JSON_REFERENCE.md](CONFIGURATION_AND_JSON_REFERENCE.md)** | Complete inventory and classification of all 23 JSON files, YAML/TOML/Gradle/Podspec configs, environment variables, and schema inconsistencies. |
| **[AI_TESTING_AND_BENCHMARK_REPORT.md](AI_TESTING_AND_BENCHMARK_REPORT.md)** | Consolidated Phase 1 (`36/36`) & Phase 2 (`15/15`) test results, webcam Runs #1–#5, 6-candidate Word Prediction benchmarks, `H4` selection rationale, and honest verification boundaries. |
| **[AI_LOCAL_SETUP_AND_INTEGRATION.md](AI_LOCAL_SETUP_AND_INTEGRATION.md)** | Step-by-step local setup, running Gaze Tracking, downloading & serving Word Prediction locally, `curl`/Swagger testing, Flutter & `.NET` integration contracts, and troubleshooting. |

> **Deep-Dive / Historical Archives:** Detailed Phase 1 engineering stories and viva materials remain preserved under [docs/gaze_tracking/README.md](gaze_tracking/README.md), and Phase 2 intermediate audits (including the static `JAIS` remote-code audit) remain preserved under [docs/word_prediction/](word_prediction/).

---

## 2. High-Level System Architecture

EyeAssist is an Augmentative and Alternative Communication (AAC) application for patients with severe motor disabilities. In **Patient Mode**, the user types on an on-screen virtual keyboard using eye gaze and accelerates communication with bilingual (Arabic & English) AI word predictions before speaking via Text-to-Speech (TTS).

The two AI modules are intentionally **decoupled** and run on **different runtime boundaries** matched to their latency and compute characteristics:

```mermaid
flowchart TB
    subgraph Device["Mobile Device — Flutter App (Patient Mode)"]
        Cam["Front Camera (Android CameraX / iOS AVFoundation)"]
        MP["MediaPipe Face Landmarker\n(On-Device: face_landmarker.task)"]
        DartEngine["EyeAssist Gaze Plugin (Dart v3 Engine)\n6-Feature -> Ridge -> One-Euro -> Blink/Drift"]
        UI["Virtual Keyboard + 4-Slot Suggestion Bar\n(Dwell Selection + Dwell-Freeze Guard)"]
        TTS["On-Device Text-to-Speech"]

        Cam --> MP --> DartEngine
        DartEngine -->|"Stream<GazePoint>\n(x, y, confidence, isSelectionSafe)"| UI
        UI --> TTS
    end

    subgraph LocalHost["Local Machine / LAN Server (No Cloud Deployment)"]
        subgraph FastAPI["Phase 2: Word Prediction Service (FastAPI :8000)"]
            Routes["REST Endpoints (/api/v1/*)"]
            Pred["WordPredictor (Decoupled Python Core)\nGPT-2 (EN) + AraGPT2 (AR) + AAC Lexicon"]
            SQLite["Isolated Per-User SQLite\n(personalization.sqlite3)"]
            Routes --> Pred --> SQLite
        end

        subgraph DotNet["ASP.NET Core Backend (.NET) — External Team"]
            AuthDB["Patient Auth & Profile DB"]
        end
    end

    UI -->|"POST /api/v1/predict\n(USB adb reverse / Wi-Fi LAN)"| Routes
    TTS -->|"POST /api/v1/personalization/learn"| Routes
    AuthDB <-->|"GET / PUT /api/v1/personalization/{user_id}\n(Optional Profile Sync / Proxy)"| Routes
```

### Why Two Different Execution Boundaries?

| Dimension | Module 1: Gaze Tracking (Phase 1) | Module 2: Word Prediction (Phase 2) |
| :--- | :--- | :--- |
| **Execution Location** | **100% On-Device** (Flutter plugin: Kotlin/Swift + Dart) | **Local Python FastAPI Service** (`uvicorn` on localhost / LAN) |
| **HTTP / REST API Required?** | **No.** Consumed directly in-process via Dart `Stream<GazePoint>`. | **Yes.** Local REST JSON API (`/api/v1/*`) consumed by Flutter and/or `.NET`. |
| **Latency Budget** | `< 10 ms` per frame (`30 FPS` real-time cursor) | `~104 ms` median (`< 200 ms` interactive dwell-typing budget) |
| **Model Footprint** | `~3.8 MB` (`face_landmarker.task`) | `~1,060 MB` disk, `~1.58 GB` RAM (`gpt2` + `aragpt2-base`) |
| **Privacy & Offline** | Camera frames never leave the device. | `EYE_ASSIST_OFFLINE=1` enforced; zero external/cloud API calls. |
| **Python Role** | Reference prototype, webcam calibration/eval, golden vector export (`python_prototype/`). | Production inference engine + REST service (`word_prediction/`). |

---

## 3. Repository Structure & File Ownership

```text
d:\Downloads\Graduation Project\
├── README.md                              # Root overview linking to AI_MASTER_GUIDE.md
├── .gitignore                             # Excludes .venv/, .cache/, runtime_data/, build artifacts
├── docs/                                  # Consolidated guides (6 master docs) + Phase 1/2 archives
│   ├── AI_MASTER_GUIDE.md                 # <-- Single Master Entry Point
│   ├── GAZE_TRACKING_COMPLETE_GUIDE.md
│   ├── WORD_PREDICTION_COMPLETE_GUIDE.md
│   ├── CONFIGURATION_AND_JSON_REFERENCE.md
│   ├── AI_TESTING_AND_BENCHMARK_REPORT.md
│   ├── AI_LOCAL_SETUP_AND_INTEGRATION.md
│   ├── gaze_tracking/                     # 14 detailed Phase 1 deep-dive & viva docs (preserved)
│   └── word_prediction/                   # 6 Phase 2 investigation, audit & benchmark docs (preserved)
├── python_prototype/                      # [Phase 1 — FROZEN] Python v3 gaze engine, webcam scripts, 36 tests
├── flutter_plugin/eye_assist_gaze/        # [Phase 1 — FROZEN] Flutter plugin (Dart v3 engine + Kotlin + Swift)
├── shared/
│   └── golden_test_vectors.json           # [Phase 1 — FROZEN] Python <-> Dart v3 parity test fixture
├── models/
│   ├── face_landmarker.task               # MediaPipe Face Landmarker binary (required by Phase 1)
│   └── calibration_profile.json           # Historical Run #1 webcam calibration profile (not shipped)
├── word_prediction/                       # [Phase 2 — ACTIVE] Independent Python engine + FastAPI + Docker
│   ├── src/eye_assist_prediction/         # core/, models/, personalization/, evaluation/, api/
│   ├── data/benchmark_eval_v1.json        # 120 held-out bilingual/AAC prompts + 4 isolation cases
│   ├── scripts/                           # download_models.py, run_server.py, benchmark & HF inspection
│   ├── tests/                             # 15 automated pytest tests (normalization, fallback, isolation, API)
│   ├── Dockerfile & docker-compose.yml    # Containerization handoff for DevOps
│   └── .cache/hf_models/                  # [Gitignored] Local pinned safetensors checkpoints
└── reports/                               # Preserved historical Phase 1 Runs #1-#5 & Phase 2 benchmark JSONs
```

---

## 4. Team Responsibility Boundaries

| Team | Owned Responsibilities | Integration Contract |
| :--- | :--- | :--- |
| **AI Team (This Repository)** | Phase 1 gaze tracking math, Python reference engine, Flutter plugin (`eye_assist_gaze`), golden parity vectors, Phase 2 bilingual Word Prediction engine, local FastAPI service, benchmarks, and docs. | Dart `EyeGazeTracker` API + OpenAPI 3.1 REST endpoints (`/api/v1/*`). |
| **Flutter Team** | Host Patient Mode UI, virtual keyboard layout & dwell timer, embedding `eye_assist_gaze` plugin (camera permissions + `face_landmarker.task` asset placement), 4-slot suggestion bar with **dwell-freeze rule**, and calling `/api/v1/predict` + `/api/v1/personalization/learn`. | See [AI_LOCAL_SETUP_AND_INTEGRATION.md](AI_LOCAL_SETUP_AND_INTEGRATION.md). |
| **`.NET` Backend Team** | Patient authentication, clinical/user database (SQL Server / PostgreSQL), optional proxy to `/api/v1/predict`, and persisting/hydrating per-patient `PersonalizationSnapshot` JSON blobs via `GET`/`PUT /api/v1/personalization/{user_id}`. | See [AI_LOCAL_SETUP_AND_INTEGRATION.md](AI_LOCAL_SETUP_AND_INTEGRATION.md). |
| **DevOps Team** | Building and running `word_prediction/Dockerfile` / `docker-compose.yml`, pre-warming `.cache/hf_models` volume once, mounting `runtime_data` SQLite volume, and configuring `EYE_ASSIST_OFFLINE=1`. | See [AI_LOCAL_SETUP_AND_INTEGRATION.md](AI_LOCAL_SETUP_AND_INTEGRATION.md). |

---

## 5. Key Code Organization Findings

During the full 152-file review, the following non-blocking organizational observations were documented (without modifying frozen production code):

1. **Clean Module Separation:** Phase 1 (`python_prototype/`, `flutter_plugin/eye_assist_gaze/`) and Phase 2 (`word_prediction/`) have zero cross-imports, separate virtual environments (`.venv` vs. `word_prediction/.venv`), and independent test suites (`36` + `15` tests).
2. **Barrel Export Surface in Phase 1:** `flutter_plugin/eye_assist_gaze/lib/eye_assist_gaze.dart` exports both the intended public API (`EyeGazeTracker`, `MediaPipeEyeGazeTracker`, `MockEyeGazeTracker`, models) and internal engine classes (`GazeEngine`, `RidgeCalibrator`, `OneEuroFilter2D`, `EvaluationMetrics`) so Dart unit tests and the example diagnostic harness can access them. Host apps should import only the public tracker and model classes.
3. **Historical Root-Level Artifacts:** `webcam_eval_report.json` (root) and `models/calibration_profile.json` are Run #1-era generated artifacts preserved for history; they are **not** required at runtime by the Flutter plugin or Phase 2 API.
4. **Editable Install Metadata:** `python_prototype/eye_assist_gaze.egg-info/` and `word_prediction/src/eye_assist_prediction.egg-info/` are local `pip install -e` build metadata folders (excluded from version control via `.gitignore`).
