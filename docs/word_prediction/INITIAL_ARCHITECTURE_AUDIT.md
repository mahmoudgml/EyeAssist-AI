# EyeAssist — Phase 2: AI Word Prediction Initial Architecture Audit

> [!IMPORTANT]
> **Audit Scope & Strict Honesty Notice:** This document records the pre-implementation repository audit of `d:\Downloads\Graduation Project` combined with the confirmed team integration boundaries (Flutter Patient Mode frontend + `.NET` Backend + independent Python AI Word Prediction engine & local FastAPI service). Phase 1 Gaze Tracking is **frozen** (zero Phase 1 files modified), and **no Phase 2 production code has been written yet**.

---

## 1. Current Repository & System Architecture Findings

### 1.1 Verified Contents of `d:\Downloads\Graduation Project`

| Subsystem / Layer | Exact Workspace Path(s) | Current State |
| :--- | :--- | :--- |
| **Phase 1 Python Gaze Engine (Frozen)** | `python_prototype/eye_assist_gaze/*.py`, `python_prototype/scripts/*.py`, `python_prototype/tests/*.py` | Complete & verified (`eye-assist-gaze==0.1.0`, Python `3.12.13`, `36/36` `pytest`, `0` `ruff` errors). |
| **Phase 1 Flutter Gaze Plugin (Frozen)** | `flutter_plugin/eye_assist_gaze/lib/**`, `android/**`, `ios/**`, `example/lib/main.dart`, `test/**` | Complete & code-audited (`schemaVersion: 3`); intentionally omits the Patient Mode virtual keyboard (`example/lib/main.dart` line 19). |
| **Phase 1 Artifacts & Docs (Frozen)** | `shared/golden_test_vectors.json`, `models/face_landmarker.task`, `reports/run1_baseline/`–`reports/run5_reproducibility/`, `docs/gaze_tracking/*.md`, `docs/FLUTTER_TEAM_NEXT_STEPS.md` | Complete handoff & defense documentation. |
| **Python Virtual Environment (`.venv`)** | `.venv/` (`numpy 2.5.5`, `mediapipe 1.3.0`, `opencv-python 5.1.0.95`, `pytest 9.2.0`, `matplotlib 3.11.2`, `sounddevice 0.5.6`) | Contains **zero** NLP/LM packages (`transformers`, `torch`, `onnxruntime`, etc.) and **zero** web API packages (`fastapi`, `uvicorn`, `pydantic`) yet. |
| **Patient Mode UI / `.NET` Backend / TTS / Existing NLP** | **Not present in this repository** | Owned by separate Flutter, `.NET` Backend, and DevOps teammates in external repositories; **zero** existing word prediction or autocomplete code exists in `d:\Downloads\Graduation Project`. |

### 1.2 Multi-Repository Team Integration Topology

Based on the repository audit and confirmed project responsibilities, EyeAssist operates across four clean module boundaries:

```mermaid
flowchart LR
    subgraph Mobile["Flutter Patient Mode App (Flutter Team)"]
        GZ["Phase 1: eye_assist_gaze Plugin\n(On-Device Camera -> GazePoint)"]
        KB["Bilingual AR/EN Virtual Keyboard\n+ 4-Slot Suggestion Bar + Dwell UI"]
        TTS["Text-to-Speech Playback"]
        GZ --> KB --> TTS
    end

    subgraph DotNet[".NET Backend Service (Backend Team)"]
        API_NET["ASP.NET Core API\nAuth, Patient Profiles,\nOptional Prediction Proxy / Sync"]
    end

    subgraph PythonAI["Phase 2: Word Prediction AI Module (This Repo — Independent)"]
        FAST["FastAPI Local REST Service\n(/api/v1/predict, /learn, /health)\nOpenAPI / Swagger"]
        ENG["Decoupled Python Prediction Engine\nAR/EN + Code-Switch Detector +\nPrefix/Typo Lexicon + Pretrained LM +\nAAC Priors + Isolated Personalization"]
        FAST --> ENG
    end

    KB <-->|"HTTP JSON (Direct LAN in dev\nor via .NET Backend)"| FAST
    KB <--> API_NET
    API_NET <-->|"HTTP JSON Contract"| FAST
```

---

## 2. Existing & Target Text-Input, Keyboard & TTS Workflow

1. **Eye-Gaze Keyboard Constraints (from Frozen Phase 1):**
   - Runs #4–#5 measured `~3.2–4.4%` horizontal error, `~8.1–8.7%` vertical error, and `~1.3–2.2%` fixation jitter, guarded by `gaze.state.isSafeForSelection && gaze.confidence >= 0.60`.
   - Every character requires `~600–1000 ms` of gaze dwell (`~1–1.5 s/char` including eye saccades). Replacing 4–8 character dwells with a **single dwell on 1 of 4 large suggestion tiles** dramatically accelerates communication.
2. **Bilingual Text Representation (`text` + `cursorPosition` + optional `languageHint`):**
   - **Arabic (`ar`):** Right-to-Left (RTL) Unicode script (`\u0600–\u06FF`), supporting Modern Standard Arabic (MSA) and everyday spoken dialects (Egyptian, Levantine, Gulf, Maghrebi) without forcing diacritics (*Tashkeel*) or a single regional dialect.
   - **English (`en`):** Standard Left-to-Right (LTR) Latin script with automatic sentence-initial and `"I"` capitalization.
   - **Mixed Arabic-English (Code-Switching):** Natural utterances such as `"أنا عندي appointment بكرة"` or `"Please افتح الشباك"` where script/context changes mid-sentence.
3. **Two Seamless Prediction Modes (`K = 4` Default Suggestions):**
   - **Current-Word Prefix Completion** *(no trailing space, e.g., `"أنا محتاج م"` or `"I feel ti"`)*: Completes the active partial word using preceding context to rank natural assistive completions (`"مياه"`, `"مساعدة"` / `"tired"`).
   - **Context-Aware Next-Word Prediction** *(trailing space or empty buffer, e.g., `"أنا حاسس بـ "` or `"Can you help "`)*: Predicts the 4 most contextually relevant next words (or high-utility AAC conversation starters when the buffer is empty).
   - **Never Forced:** Predictions appear passively in the 4-tile suggestion bar; the user is never forced to accept a suggestion (no aggressive auto-replace on Space).
4. **Interaction With Sentence Building & TTS:**
   - Selecting a suggestion replaces `replaceLength` characters of the active prefix and appends `" "` (so the next 4 next-word predictions load immediately).
   - Pressing **SPEAK** sends the completed sentence to TTS and optionally invokes the personalization endpoint (`/api/v1/personalization/learn`) under the isolated `user_id` so future suggestions adapt to the patient's recurring vocabulary and phrases.

---

## 3. Recommended Location & Module Structure in This Repository

To protect Phase 1 completely while keeping the AI engine independent of FastAPI:

```text
d:\Downloads\Graduation Project\
├── python_prototype/                  # FROZEN Phase 1 Python Gaze Engine (untouched)
├── flutter_plugin/eye_assist_gaze/    # FROZEN Phase 1 Flutter Gaze Plugin (untouched)
├── reports/                           # FROZEN Phase 1 Runs #1–#5 (untouched)
├── word_prediction/                   # NEW Phase 2 Independent Python Package & Service
│   ├── pyproject.toml                 # Isolated dependencies & CLI/server entrypoints
│   ├── Dockerfile & docker-compose.yml# Optional reproducible local containerization
│   ├── src/eye_assist_prediction/
│   │   ├── core/                      # Pure Python engine (zero FastAPI imports!)
│   │   ├── models/                    # Pretrained LM adapter, Prefix/N-gram index, AAC priors
│   │   ├── personalization/           # Isolated per-patient store (local SQLite/JSON + .NET-ready interface)
│   │   ├── evaluation/                # Recall@4, MRR, latency, memory & dataset evaluator
│   │   └── api/                       # Thin FastAPI REST wrapper, Pydantic schemas, Swagger docs
│   ├── data/                          # Licensed AAC vocabulary, starter phrases & eval benchmark sets
│   └── tests/                         # Unit, multilingual, AAC, personalization & FastAPI tests
└── docs/word_prediction/              # Audit, candidate comparison, API contract, .NET/Flutter/DevOps guides
```

---

## 4. Local FastAPI Service vs. On-Device Trade-Offs (Justified)

Per the confirmed project delivery architecture, Phase 2 is delivered as an **independent Python AI engine + local FastAPI REST API** (consumed by Flutter and/or the `.NET` Backend, with DevOps handling deployment later):

- **Why a decoupled Python Engine + FastAPI REST API fits Phase 2 best:**
  1. Unlocks mature Python NLP & Hugging Face / ONNX ecosystems (`transformers`, `onnxruntime`, Unicode/Arabic normalization) for true **bilingual Arabic + English + code-switching context modeling** without bloating the Flutter mobile binary by hundreds of megabytes.
  2. Provides an instant language-agnostic **OpenAPI / Swagger** contract (`http://localhost:8000/docs`) that both the **C# `.NET` Backend** (`HttpClient`) and **Flutter** (`dio`/`http`) can integrate cleanly.
  3. Keeping `eye_assist_prediction.core` strictly independent from `eye_assist_prediction.api` ensures the engine can run standalone in Python scripts/tests, behind FastAPI on a local developer machine (including LAN access from a physical phone), or inside Docker for DevOps.
- **Latency & Assistive UX Safeguards Required Over HTTP:**
  - Target local CPU inference latency: **`< 50 ms` P50, `< 120 ms` P95** so suggestions render before the patient's eye completes its `~250–350 ms` saccade to the suggestion bar.
  - Flutter client should **debounce keystrokes (`~30–50 ms`)**, cancel superseded in-flight HTTP requests, and **freeze the 4 suggestion tiles whenever gaze dwell progress is active (`> 0%`)** on the suggestion bar so buttons never shift underneath a user's gaze.

---

## 5. Privacy & Patient Isolation Requirements

- **100% Local Execution (Zero External/Paid Cloud APIs):** All model weights and lexicons run locally on the developer/host machine; patient text is never sent to OpenAI, Gemini, or any external third-party API.
- **Strict Per-Patient Isolation (`user_id`):** Personalization profiles are strictly partitioned by `user_id` (validated slug/UUID), never shared across patients, never logged in plain text in server console logs, and support explicit export/sync (for future `.NET` Backend storage) and `DELETE /api/v1/personalization/{user_id}` reset.

---

## 6. Next Document in Workflow

See **[CANDIDATE_EVALUATION_AND_RECOMMENDATION.md](CANDIDATE_EVALUATION_AND_RECOMMENDATION.md)** for the full investigation of existing open-source AAC engines, keyboard libraries, and Arabic/English/multilingual pretrained models, the evidence-based architecture selection, evaluation benchmark design (`Recall@4`, `MRR`, latency, RAM), API contract, and implementation plan awaiting approval.
