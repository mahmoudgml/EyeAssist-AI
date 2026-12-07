# EyeAssist Phase 2 — Bilingual AAC Word Prediction (`eye-assist-prediction`)

Local, privacy-preserving **Arabic & English** context-aware word completion, next-word prediction, and isolated per-patient personalization engine + FastAPI REST service for **EyeAssist Patient Mode**.

> **Phase 1 Freeze Notice:** This module lives exclusively under `word_prediction/`, `docs/word_prediction/`, and `reports/word_prediction/`. It has zero runtime or package coupling to the frozen Phase 1 Gaze Tracking engine (`python_prototype/`, `flutter_plugin/eye_assist_gaze/`).

---

## Key Capabilities

- **Bilingual & Multi-Dialect Friendly:** Supports Modern Standard Arabic (MSA) and everyday colloquial Arabic (Egyptian, Levantine, Gulf, Maghrebi) without forcing a single dialect, alongside standard English and mixed Arabic-English code-switching.
- **Soft Orthographic Arabic Matching:** Handles Alef/Hamza variants (`أ / إ / آ / ا`), Taa Marbuta (`ة / ه`), Alef Maqsura (`ى / ي`), Tatweel, and diacritics transparently during prefix lookup while returning clean surface forms.
- **Prefix Completion + Next-Word Prediction:** Automatically detects whether the patient is mid-word or at a word boundary and returns **`K = 4` suggestions by default** with exact `replace_length` and `insert_text` instructions for virtual-keyboard text buffers.
- **Empirically Selected Hybrid Architecture:** Combines:
  1. **Dual Specialized Causal Language Models (`dual_gpt2_aragpt2` default):** `openai-community/gpt2` (`124M`, MIT) for English + `aubmindlab/aragpt2-base` (`135M`, Apache-2.0) for Arabic — achieving **`80.83%` overall `Recall@4`** and **`103.8 ms` median CPU latency** offline.
  2. **Curated Bilingual AAC Lexicon & Bigram Priors:** Prioritizes high-value assistive communication phrases (needs, medical comfort, pain/feelings, assistance, family, polite expressions).
  3. **Modular Optional Frequency Provider:** Supports `wordfreq` when installed (`WordfreqLexiconProvider`) and falls back cleanly to `BuiltInLexiconProvider` when absent or disabled.
  4. **Isolated Per-Patient Personalization (`user_id`):** Bounded Laplace-smoothed unigram + bigram adaptation stored locally in SQLite (`WAL` mode) or synced via JSON snapshots with the `.NET` Backend — with **0 cross-user leakage**.
  5. **Graceful Offline Fallback:** If neural checkpoints are absent or encounter runtime errors, the engine automatically serves sub-millisecond (`0.19 ms` P50) AAC + lexical predictions without downtime.

---

## Package Structure

```text
word_prediction/
├── pyproject.toml
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── data/
│   └── benchmark_eval_v1.json          # 120 held-out bilingual/mixed/AAC prompts + 4 isolation cases
├── scripts/
│   ├── download_models.py              # One-time pinned-SHA checkpoint downloader (safetensors only)
│   ├── run_server.py                   # Local Uvicorn FastAPI launcher
│   ├── inspect_hf_models.py            # Hugging Face revision/license/size inspector
│   └── run_single_candidate.py         # Isolated subprocess benchmark runner
├── src/eye_assist_prediction/
│   ├── core/
│   │   ├── schemas.py                  # Pydantic v2 domain models (decoupled from FastAPI)
│   │   ├── text_processing.py          # Script/language detection, Arabic normalization, buffer split
│   │   └── predictor.py                # Hybrid log-linear fusion & graceful fallback coordinator
│   ├── models/
│   │   ├── aac_lexicon.py              # Curated English + MSA/multi-dialect Arabic AAC vocabulary
│   │   ├── lexical_engine.py           # Modular LexiconProvider (BuiltIn + optional Wordfreq)
│   │   ├── neural_lm.py                # Pinned safetensors CausalLM + DualMonolingualCausalLM
│   │   └── registry.py                 # Profile factory (dual_gpt2_aragpt2, lightweight, etc.)
│   ├── personalization/
│   │   └── store.py                    # Thread-safe SQLite & In-Memory isolated per-user stores
│   ├── evaluation/
│   │   └── benchmark.py                # Recall@4, MRR@4, latency (P50/P95), RSS, & isolation harness
│   └── api/
│       └── app.py                      # FastAPI REST endpoints + OpenAPI / Swagger schema
└── tests/                              # Automated pytest suite (normalization, fallback, isolation, API)
```

---

## Quick Start (Local Development)

### 1. Create Virtual Environment & Install

From the repository root (`d:\Downloads\Graduation Project`):

```powershell
uv venv word_prediction\.venv --python 3.12
uv pip install --python word_prediction\.venv\Scripts\python.exe --extra-index-url https://download.pytorch.org/whl/cpu -e "word_prediction[all]"
```

*(Standard `python -m venv` + `pip install --extra-index-url https://download.pytorch.org/whl/cpu -e "word_prediction[all]"` also works identically.)*

### 2. Download Pinned Pretrained Checkpoints Once

```powershell
word_prediction\.venv\Scripts\python.exe word_prediction\scripts\download_models.py --profile dual_gpt2_aragpt2
```

Available `--profile` options:
- `dual_gpt2_aragpt2` *(Recommended default — `1,060 MB` disk, `~1.58 GB` RAM, `80.8%` R@4, `104 ms` P50)*
- `dual_distilgpt2_aragpt2` *(Lower-RAM alternative — `874 MB` disk, `~1.42 GB` RAM, `78.3%` R@4, `54 ms` P50)*
- `qwen2_5_0_5b` *(Single multilingual model — `953 MB` disk, `~2.48 GB` RAM, `75.8%` R@4, `253 ms` P50)*

*(Model weights are saved under `word_prediction/.cache/hf_models/`, which is gitignored.)*

### 3. Run the Local FastAPI Server (100% Offline Runtime)

```powershell
# Localhost only (for same-machine testing or Android `adb reverse tcp:8000 tcp:8000`):
word_prediction\.venv\Scripts\python.exe word_prediction\scripts\run_server.py --host 127.0.0.1 --port 8000

# Bind to LAN interface so a physical phone on the same Wi-Fi can reach the PC:
word_prediction\.venv\Scripts\python.exe word_prediction\scripts\run_server.py --host 0.0.0.0 --port 8000
```

Interactive Swagger / OpenAPI UI: `http://127.0.0.1:8000/docs`

---

## Configuration Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `EYE_ASSIST_PROFILE` | `auto` | `auto`, `dual_gpt2_aragpt2`, `dual_distilgpt2_aragpt2`, `qwen2_5_0_5b`, or `lightweight` |
| `EYE_ASSIST_OFFLINE` | `1` | `1` enforces `local_files_only=True` (zero external network calls at runtime) |
| `EYE_ASSIST_CACHE_DIR` | `word_prediction/.cache/hf_models` | Directory holding pinned model checkpoints |
| `EYE_ASSIST_DB_PATH` | `word_prediction/runtime_data/personalization.sqlite3` | SQLite file for isolated per-user personalization |
| `EYE_ASSIST_PREFER_WORDFREQ` | `1` | Set to `0` to disable `wordfreq` and use `BuiltInLexiconProvider` exclusively |
| `EYE_ASSIST_IN_MEMORY_STORE` | `0` | Set to `1` for ephemeral in-memory personalization |

---

## Running Lint & Automated Tests

```powershell
word_prediction\.venv\Scripts\ruff.exe check --config word_prediction\pyproject.toml word_prediction
word_prediction\.venv\Scripts\pytest.exe -c word_prediction\pyproject.toml word_prediction\tests -v
```

---

## Licenses, Model Provenance & Attribution Notices

- **EyeAssist Word Prediction Code:** Apache-2.0
- **Pinned Pretrained Checkpoints (Downloaded On Demand, Not Committed to Git):**
  - `openai-community/gpt2` (`607a30d783dfa663caf39e06633721c8d4cfcd7e`) — **MIT License**
  - `aubmindlab/aragpt2-base` (`257d7289dac3605a6cd903ff71d67a52fc5d09aa`) — **Apache-2.0 License** (Antoun, Baly, & Hajj, AUB MIND Lab, 2020)
  - `distilbert/distilgpt2` (`2290a62682d06624634c1f46a6ad5be0f47f38aa`) — **Apache-2.0 License**
  - `Qwen/Qwen2.5-0.5B` (`060db6499f32faf8b98477b0a26969ef7d8b9987`) — **Apache-2.0 License**
- **Excluded Model (`inceptionai/jais-family-590m`):** Excluded unexecuted following static security and compatibility audit (`docs/word_prediction/JAIS_REMOTE_CODE_AUDIT.md`).
- **Optional Dependency — `wordfreq` (Dual Code / Data License Notice):**
  - **`wordfreq` Library Code:** Licensed under the **Apache License 2.0** ( Robyn Speer / Luminoso Technologies, Inc.).
  - **`wordfreq` Underlying Word-Frequency Data:** Licensed under **Creative Commons Attribution-ShareAlike 4.0 International (`CC BY-SA 4.0`)**.
  - **Attribution:** *This optional lexical ranking provider uses word frequency lists compiled by Robyn Speer (`wordfreq`, https://github.com/rspeer/wordfreq), integrating data from Wikipedia, OpenSubtitles, SUBTLEX, Google Books Ngrams, OSCAR, Twitter, and Leeds Internet Corpora under CC BY-SA 4.0.*
  - **Redistribution & Modularity Policy:** EyeAssist does **not** copy, extract, or redistribute any `wordfreq` data files inside this repository. Furthermore, `wordfreq` is encapsulated behind `LexiconProvider` (`src/eye_assist_prediction/models/lexical_engine.py`) and can be disabled at any time via `EYE_ASSIST_PREFER_WORDFREQ=0` (or uninstalled completely), seamlessly falling back to `BuiltInLexiconProvider`.
