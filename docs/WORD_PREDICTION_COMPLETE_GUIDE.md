# Phase 2 — Word Prediction Complete Technical Guide

**Package:** `eye-assist-prediction` `v0.1.0` ([word_prediction/](../word_prediction/))  
**Execution Model:** 100% Local Python Engine + Local FastAPI REST Service (`uvicorn`) — **no cloud/online deployment exists**  
**Selected Default Profile:** `H4_dual_gpt2_aragpt2` (`EYE_ASSIST_PROFILE=auto` / `dual_gpt2_aragpt2`)

---

## 1. Selected Models & Pinned Revisions

Following empirical offline benchmarking across 6 candidate configurations ([AI_TESTING_AND_BENCHMARK_REPORT.md](AI_TESTING_AND_BENCHMARK_REPORT.md)), EyeAssist selected a **Dual Specialized Causal LM** architecture paired with a bilingual AAC lexicon and isolated per-patient personalization:

| Role | Model Checkpoint | Pinned Commit SHA | Parameters | Vocab Size | Disk (`safetensors`) | License |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **English Specialist (Default)** | `openai-community/gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | `124M` | `50,257` | `525.44 MB` | MIT |
| **Arabic Specialist (Default)** | `aubmindlab/aragpt2-base` | `257d7289dac3605a6cd903ff71d67a52fc5d09aa` | `135M` | `64,000` | `534.56 MB` | Apache-2.0 |
| **Lighter EN Alt (`dual_distilgpt2_aragpt2`)** | `distilbert/distilgpt2` | `2290a62682d06624634c1f46a6ad5be0f47f38aa` | `82M` | `50,257` | `339.20 MB` | Apache-2.0 |
| **Multilingual Alt (`qwen2_5_0_5b`)** | `Qwen/Qwen2.5-0.5B` | `060db6499f32faf8b98477b0a26969ef7d8b9987` | `494M` | `151,936` | `953.28 MB` | Apache-2.0 |
| **Excluded Model (`JAIS`)** | `inceptionai/jais-family-590m` | `b3aee8237e54f9f714c08cde4f4382590b744984` | `590M` | `84,992` | `2,941.55 MB` | Excluded unexecuted (see [JAIS_REMOTE_CODE_AUDIT.md](word_prediction/JAIS_REMOTE_CODE_AUDIT.md)) |

**Security Enforcement:** Every production model uses `trust_remote_code=False` and `use_safetensors=True`. `HuggingFaceCausalLM` explicitly raises `ValueError` if `trust_remote_code=True` is ever attempted without a 40-character hex commit SHA.

---

## 2. End-to-End Prediction Pipeline

```mermaid
flowchart TB
    In["PredictRequest\n(text, max_suggestions=4, language_hint='auto', user_id)"] --> TP["1. Text Processing & Language Detection\n(core/text_processing.py)\nSplit context + active_prefix; detect ar/en/mixed"]
    TP --> Mode{"Prediction Mode"}
    Mode -->|"Empty buffer"| Empty["AAC Sentence Starters\n(models/aac_lexicon.py)"]
    Mode -->|"Mid-word (prefix != '')"| Pref["2A. Prefix Completion\nLexical prefix index + single-token LM\n+ 1-edit gaze-typo fallback"]
    Mode -->|"Word boundary (trailing space)"| Next["2B. Next-Word Prediction\nDualMonolingualCausalLM (same-script clause)\n+ AAC N-gram priors"]
    Pref --> Fuse["3. Hybrid Log-Linear Fusion\n(core/predictor.py)\nLM + AAC N-gram + AAC Boost + Zipf + User History"]
    Next --> Fuse
    Pers["Isolated Per-User SQLite Store\n(personalization/store.py)"] -->|"Unigram / Bigram / Trigram boost\n(strictly scoped by user_id)"| Fuse
    Empty --> Out["PredictResponse\n(top-4 SuggestionItem with replace_length & insert_text)"]
    Fuse --> Out
```

### Key Subsystems & Source File Responsibilities

| File (`word_prediction/src/eye_assist_prediction/`) | Responsibility | Inputs / Outputs | Classification |
| :--- | :--- | :--- | :--- |
| `core/schemas.py` | Pydantic v2 domain models (`PredictRequest`, `PredictResponse`, `SuggestionItem`, `LearnEventRequest`, `PersonalizationSnapshot`, `HealthStatus`) decoupled from FastAPI. | JSON/Python dicts ↔ validated schemas | Production |
| `core/text_processing.py` | Unicode script analysis (`ar`/`en`/`mixed`), optional `Lingua` adapter, soft Arabic normalizer (`أ/إ/آ→ا`, `ة→ه`, `ى→ي`, strip diacritics/tatweel), and context/prefix splitter. | Raw text + `language_hint` → `ParsedInputContext` | Production |
| `models/aac_lexicon.py` | Curated 6-domain bilingual AAC sentences (MSA + Egyptian/Levantine/Gulf Arabic + English), starters, core conversational words, and `SUPPRESSED_TOKENS` filter. | Static domain corpus & tuples | Production |
| `models/lexical_engine.py` | Modular `LexiconProvider` (`BuiltInLexiconProvider` + optional `WordfreqLexiconProvider`), normalized prefix index, 1-edit typo fallback, and AAC bigram/trigram priors. | Context/prefix/lang → `list[LexicalCandidate]` | Production |
| `models/neural_lm.py` | `HuggingFaceCausalLM` (last-token-only `lm_head[:, -1:, :]`, exact `_boundary_mask`, 3-step Arabic subword assembly, LRU KV cache) + `DualMonolingualCausalLM` (routes `en` → GPT-2, `ar` → AraGPT2, extracts trailing same-script clause for mixed sentences). | Context + target lang → `dict[word, log_prob]` | Production |
| `models/registry.py` | Pinned SHA registry, cache discovery, `EYE_ASSIST_PROFILE` factory (`auto` → `dual_gpt2_aragpt2` → `dual_distilgpt2_aragpt2` → `qwen2_5_0_5b` → `lightweight`), and graceful offline fallback. | Env vars / args → `WordPredictor` | Production |
| `personalization/store.py` | Thread-safe `SQLitePersonalizationStore` (`WAL` mode, `@contextmanager` closing connections cleanly) & `InMemoryPersonalizationStore` with strict `user_id` isolation and JSON snapshot export/import. | `user_id` + text/snapshot → personal scores / JSON | Production |
| `core/predictor.py` | `WordPredictor` orchestrator: fuses neural, lexical, AAC, and user-history scores; catches runtime neural errors to fall back automatically (`fallback_used=True`). | `PredictRequest` → `PredictResponse` | Production |
| `api/app.py` | FastAPI REST service (`create_app`), CORS middleware, lifespan management, `user_id` validation, and OpenAPI 3.1 / Swagger schema. | HTTP JSON → HTTP JSON | Production |
| `evaluation/benchmark.py` | Offline evaluator computing soft/strict `Recall@4`, `MRR@4`, P50/P95/Mean/Max latency, RSS delta, disk MB, and personalization/isolation checks. | `WordPredictor` + dataset JSON → report JSON | Evaluation |

---

## 3. Model Download, Offline Mode & No-Model Fallback

1. **One-Time Pinned Download:** `word_prediction/scripts/download_models.py --profile dual_gpt2_aragpt2` queries Hugging Face Hub metadata for the exact pinned commit SHAs and downloads only config, tokenizer, and `model.safetensors` files via `curl.exe -fL -C -` into `word_prediction/.cache/hf_models/shared_models/` (gitignored).
2. **Strict Offline Runtime (`EYE_ASSIST_OFFLINE=1` default):** `local_files_only=True` is enforced at startup—zero external network calls are made while serving predictions.
3. **Automatic No-Model Fallback:**
   - If neural weights are missing from `.cache/hf_models` (or `EYE_ASSIST_PROFILE=lightweight`), `registry.py` returns `neural_lm = None` and serves `BuiltInLexiconProvider` or `WordfreqLexiconProvider` (`0.19–0.69 ms` latency).
   - If a loaded neural model throws an exception during inference, `WordPredictor` catches it, sets `fallback_used = true`, and returns valid lexical/AAC suggestions without failing the HTTP request.

---

## 4. FastAPI REST Endpoints

| Method | Path | Purpose |
| :---: | :--- | :--- |
| `GET` | `/api/v1/health` | Readiness, active `model_id`, `neural_loaded`, `lexical_backend`, `supported_languages`, `uptime_seconds`. |
| `POST` | `/api/v1/predict` | Returns top-`K` (default `4`) `SuggestionItem` objects with `text`, `insert_text`, `replace_length`, `score`, `kind`, `language`, `source`. |
| `POST` | `/api/v1/personalization/learn` | Records a committed word or spoken sentence into `user_id`'s isolated profile. |
| `GET` | `/api/v1/personalization/{user_id}` | Exports `user_id`'s JSON `PersonalizationSnapshot` (for `.NET` Backend persistence). |
| `PUT` | `/api/v1/personalization/{user_id}` | Imports/hydrates a `PersonalizationSnapshot` into `user_id`'s profile. |
| `DELETE` | `/api/v1/personalization/{user_id}` | Deletes all learned counts for `user_id` without affecting other patients. |
| `GET` | `/docs` & `/openapi.json` | Interactive Swagger UI and OpenAPI 3.1 specification. |

---

## 5. Licensing, Resource Requirements & Limitations

- **Resource Requirements (`H4_dual_gpt2_aragpt2`):** `~1,060 MB` disk, `~1,581 MB` process RSS on CPU, `~17.3 s` cold load, `103.8 ms` median latency (`175.8 ms` P95).
- **`wordfreq` Dual License & Modularity:** `wordfreq` Python code is **Apache-2.0**; its bundled word-frequency tables are **CC BY-SA 4.0** (Robyn Speer). EyeAssist does **not** copy or redistribute `wordfreq` data files and runs cleanly with `EYE_ASSIST_PREFER_WORDFREQ=0` (`BuiltInLexiconProvider`).
- **Known Limitations:**
  - Cross-script semantic dependencies in `mixed_code_switch` (`0.7000` `Recall@4` on `H4` vs. `0.9000` on unified `Qwen2.5-0.5B`) are bounded because monolingual GPT-2 / AraGPT2 see only the trailing same-script clause.
  - `transformers 5.26.0` emits a non-blocking `FutureWarning` on `GPT2LMHeadModel.forward` `past_key_values` (scheduled for `transformers 5.40.0`).
  - No cloud hosting, multi-worker GPU batching, or `.NET`/Flutter live UI testing has been performed yet.
