# EyeAssist AI

Modular, 100% local AI subsystems for **EyeAssist**, an Augmentative and Alternative Communication (AAC) application for patients with severe motor disabilities.

- **Phase 1 — Eye-Gaze Tracking (`flutter_plugin/eye_assist_gaze/` + `python_prototype/`):** Runs **100% on-device** inside Flutter using MediaPipe Face Landmarker (`models/face_landmarker.task`) and a 6-feature binocular v3 engine (Ridge calibration, One-Euro filter, blink-onset freeze, posture-drift safety). **Camera frames never leave the device** and no backend API is required.
- **Phase 2 — Bilingual AAC Word Prediction (`word_prediction/`):** Local Python engine and FastAPI REST service supporting Arabic (MSA + multi-dialect), English, and mixed input via `openai-community/gpt2` + `aubmindlab/aragpt2-base` (`H4` accepted baseline: `80.83%` `Recall@4` on the 120-prompt held-out evaluation dataset, `103.8 ms` median CPU latency, isolated per-patient SQLite personalization, and automatic no-model fallback).

---

## Architecture

```mermaid
flowchart LR
    subgraph Device["Mobile Device — Flutter App (On-Device)"]
        Cam["Front Camera"] --> Gaze["EyeAssist Gaze Plugin (Dart v3)\nMediaPipe Face Landmarker\n(Camera frames never leave device)"]
        Gaze -->|"In-process Stream<GazePoint>"| UI["Patient Mode Keyboard\n& 4-Slot Suggestion Bar"]
    end

    subgraph Backend["Local / Server Services"]
        DotNet["ASP.NET Core Backend (.NET)\nAuth, Proxy & Profile DB"]
        PyAPI["Python FastAPI Service (:8000)\nGPT-2 + AraGPT2 + AAC + SQLite"]
    end

    UI -->|"HTTPS (Intended Flow)"| DotNet
    DotNet -->|"POST /api/v1/predict\n/api/v1/personalization/*"| PyAPI
```

---

## Repository Layout

```text
.
├── python_prototype/                  # Phase 1: Python v3 gaze reference engine, webcam scripts, 36 tests
├── flutter_plugin/eye_assist_gaze/    # Phase 1: On-device Flutter plugin (Dart v3 + Android Kotlin + iOS Swift)
├── models/face_landmarker.task        # Phase 1: MediaPipe Face Landmarker binary (included for clean clone)
├── shared/golden_test_vectors.json    # Phase 1: Python <-> Dart v3 parity test fixture
├── word_prediction/                   # Phase 2: Bilingual Word Prediction engine, FastAPI API, 15 tests, Docker
├── docs/                              # Master guides, integration contracts, deep-dives & audit archive
└── reports/                           # Preserved Phase 1 Runs #1–#5 & Phase 2 benchmark JSON artifacts
```

---

## Quick Start (Local)

### Phase 1 — Gaze Tracking (Python Reference & Tests)
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r python_prototype\requirements.txt -e python_prototype pytest ruff
.\.venv\Scripts\pytest.exe python_prototype\tests -q
.\.venv\Scripts\python.exe python_prototype\scripts\run_webcam_prototype.py --camera-index 0 --fullscreen
```

### Phase 2 — Word Prediction (Local Offline FastAPI Service)
```powershell
python -m venv word_prediction\.venv
word_prediction\.venv\Scripts\pip.exe install --extra-index-url https://download.pytorch.org/whl/cpu -e "word_prediction[all]"
word_prediction\.venv\Scripts\python.exe word_prediction\scripts\download_models.py --profile dual_gpt2_aragpt2
word_prediction\.venv\Scripts\pytest.exe -c word_prediction\pyproject.toml word_prediction\tests -q
word_prediction\.venv\Scripts\python.exe word_prediction\scripts\run_server.py --host 127.0.0.1 --port 8000
```
Interactive Swagger UI: `http://127.0.0.1:8000/docs`

---

## Documentation

| Start Here | What You'll Find |
| :--- | :--- |
| **[AI Master Guide](docs/AI_MASTER_GUIDE.md)** | Complete architecture, module boundaries, and Flutter / `.NET` / DevOps responsibilities. |
| **[Gaze Tracking Guide](docs/GAZE_TRACKING_COMPLETE_GUIDE.md)** | Phase 1 algorithms, Python↔Dart mapping, model assets, and Flutter plugin contract. |
| **[Word Prediction Guide](docs/WORD_PREDICTION_COMPLETE_GUIDE.md)** | Phase 2 `H4` models, tokenization, AAC lexicon, personalization, FastAPI endpoints, and fallback. |
| **[Local Setup & Integration](docs/AI_LOCAL_SETUP_AND_INTEGRATION.md)** | Installation, API smoke tests, Flutter & `.NET` contracts, device networking, and troubleshooting. |
| **[Testing & Benchmark Report](docs/AI_TESTING_AND_BENCHMARK_REPORT.md)** | Consolidated Phase 1 (`36/36`) & Phase 2 (`15/15`) test results, benchmarks, and pending external checks. |
| **[Full Documentation Index](docs/README.md)** | Complete catalog of all core guides, deep-dive references, viva docs, and historical audits. |
