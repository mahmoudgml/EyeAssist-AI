# EyeAssist Phase 2 — Word Prediction Accepted Baseline (H4 Freeze)

**Status:** **ACCEPTED & FROZEN BASELINE** (Phase 3 Integration & Handoff Preparation)  
**Baseline Date:** 2026-12-07  
**Baseline Profile:** `H4_dual_gpt2_aragpt2` (`EYE_ASSIST_PROFILE=auto` / `dual_gpt2_aragpt2`)  
**Package:** `eye-assist-prediction` `v0.1.0` ([word_prediction/](../word_prediction/))  
**Deployment Scope:** 100% Local Execution (Local Python Engine + Local FastAPI Service — **no cloud deployment**)

> **Baseline Selection Note:** `H4_dual_gpt2_aragpt2` is formally accepted as the **best overall balanced baseline** for EyeAssist (`80.83%` overall `Recall@4`, `0.6660` overall `MRR@4`, `103.8 ms` median CPU latency, `1.58 GB` RSS). It is **not** the highest-scoring model in every individual benchmark category: `Qwen2.5-0.5B` and `Qwen3-0.6B-Base` scored higher on `en_next_word` (`0.95` vs. `0.85`) and `mixed_code_switch` (`0.90` vs. `0.70`), while `H3_dual_distilgpt2_aragpt2` had lower CPU latency (`54.0 ms` vs. `103.8 ms` P50) and lower RAM (`1.42 GB` vs. `1.58 GB`). `H4` was selected because it delivers the strongest combined bilingual + AAC performance (`>2×` higher Arabic next-word `Recall@4` than Qwen and `0.80` on `aac_daily`) within real-time CPU latency and memory budgets.

---

## 1. Selected Models & Pinned Revisions

All production checkpoints are strictly pinned to verified Hugging Face commit SHAs with `trust_remote_code=False` and `use_safetensors=True` ([registry.py](../word_prediction/src/eye_assist_prediction/models/registry.py)):

| Role | Repository ID | Pinned Commit SHA | Params | Vocab | Weights Size | License |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **English Specialist** | `openai-community/gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | `124M` | `50,257` | `525.44 MB` | MIT |
| **Arabic Specialist** | `aubmindlab/aragpt2-base` | `257d7289dac3605a6cd903ff71d67a52fc5d09aa` | `135M` | `64,000` | `534.56 MB` | Apache-2.0 |

- **Lexical & AAC Layer:** Curated bilingual MSA + multi-dialect AAC bank ([aac_lexicon.py](../word_prediction/src/eye_assist_prediction/models/aac_lexicon.py)) + modular `LexiconProvider` ([lexical_engine.py](../word_prediction/src/eye_assist_prediction/models/lexical_engine.py)) supporting optional `wordfreq` (Apache-2.0 code / CC BY-SA 4.0 data — never redistributed in this repo) or standalone `BuiltInLexiconProvider` (`EYE_ASSIST_PREFER_WORDFREQ=0`).
- **Excluded Model:** `inceptionai/jais-family-590m` (`@b3aee823`) remains excluded unexecuted ([JAIS_REMOTE_CODE_AUDIT.md](word_prediction/JAIS_REMOTE_CODE_AUDIT.md)).

---

## 2. Frozen API Endpoints & Request/Response Contract

Implemented in [app.py](../word_prediction/src/eye_assist_prediction/api/app.py) and [schemas.py](../word_prediction/src/eye_assist_prediction/core/schemas.py) (`extra="forbid"` enforced on request models):

| Method | Endpoint | Purpose |
| :---: | :--- | :--- |
| `GET` | `/api/v1/health` | Service readiness, active `model_id`, `neural_loaded`, `lexical_backend`, `supported_languages`, `uptime_seconds`. |
| `POST` | `/api/v1/predict` | Returns top-`K` (default `4`) context-aware completions or next-word predictions. |
| `POST` | `/api/v1/personalization/learn` | Records a committed word or spoken sentence into `user_id`'s isolated profile. |
| `GET` | `/api/v1/personalization/{user_id}` | Exports `user_id`'s `PersonalizationSnapshot` JSON (for `.NET` Backend persistence). |
| `PUT` | `/api/v1/personalization/{user_id}` | Imports/hydrates a `PersonalizationSnapshot` JSON into `user_id`'s profile. |
| `DELETE` | `/api/v1/personalization/{user_id}` | Deletes all learned personalization counts for `user_id`. |
| `GET` | `/docs` & `/openapi.json` | Interactive Swagger UI and OpenAPI 3.1 schema. |

### Exact `PredictRequest` Schema (`extra="forbid"`)
```json
{
  "text": "لو سمحت أنا محتاج ",
  "cursor_position": null,
  "max_suggestions": 4,
  "language_hint": "auto",
  "user_id": "patient_01"
}
```
- **Allowed fields only:** `text` (`0..2000` chars), `cursor_position` (`int | null`), `max_suggestions` (`1..10`, default `4`), `language_hint` (`"auto"` | `"ar"` | `"en"`), `user_id` (`1..128` chars `[A-Za-z0-9_.-]` or `null`).
- **Response (`PredictResponse`):** Returns `suggestions[]` (`text`, `insert_text` with trailing space included, `replace_length`, `kind`, `language`, `score`, `source`), `detected_language`, `target_language`, `prediction_mode` (`"empty"` | `"next_word"` | `"prefix_completion"`), `active_prefix`, `latency_ms`, `model_id`, `fallback_used`.

### Exact `LearnEventRequest` Schema (`extra="forbid"`)
```json
{
  "user_id": "patient_01",
  "text": "الدكتور طارق بيزورني كل يوم",
  "language": "auto",
  "selected_suggestion": true
}
```

---

## 3. Supported Languages & Known Limitations

- **Supported:** Arabic (MSA + multi-dialect friendly across Egyptian, Levantine, Gulf, Maghrebi with soft Hamza/Taa-Marbuta/Alef-Maqsura matching), English, and mixed Arabic-English code-switching.
- **Known Limitations (Preserved in Baseline):**
  1. **Mixed-Language Next-Word Prediction:** When a trailing same-script clause is only 1–2 words after a script switch (e.g., `"أنا محتاج أتكلم مع ال doctor "` or `"Please هات لي "`), monolingual specialists see only the trailing same-script clause and tend to predict generic function words rather than cross-script semantic nouns.
  2. **Short 2-Character English AAC Prefixes:** On very short prefixes (e.g., `"I am very th"`), general GPT-2 priors (`thankful`, `thrilled`) can outrank AAC terms (`thirsty`) until a 3rd character is typed.
  3. **Library Deprecation Warning:** `transformers 5.26.0` emits a non-blocking `FutureWarning` on `GPT2LMHeadModel.forward` `past_key_values` (scheduled for `transformers 5.40.0`).

---

## 4. Confirmed Benchmark & Live Test Results

### 4.1 Offline Benchmark ([bench_H4_dual_gpt2_aragpt2.json](../reports/word_prediction/bench_H4_dual_gpt2_aragpt2.json))
- **Overall (`120` prompts, `K = 4`):** `Recall@4 = 0.8083`, `MRR@4 = 0.6660`, `strict_recall_at_4 = 0.6667`, `strict_mrr_at_4 = 0.5549`.
- **Per-Slice `Recall@4` / `MRR@4` (`20` prompts each):**
  - `en_next_word`: `0.8500` / `0.6708`
  - `ar_next_word`: `0.6500` / `0.5583`
  - `en_prefix`: `1.0000` / `0.9042`
  - `ar_prefix`: `0.8500` / `0.7625`
  - `mixed_code_switch`: `0.7000` / `0.5500`
  - `aac_daily`: `0.8000` / `0.5500`

### 4.2 Confirmed Live Local API Tests (`http://127.0.0.1:8000`, `neural_loaded: true`)
- **Arabic next-word:** `"لو سمحت أنا محتاج "` → `["مساعدة", "أن", "في", "حاجة"]` (`141.2 ms`); `"السلام عليكم ورحمة الله "` → `["وبركاته", "تعالى", "عايز", "ممكن"]` (`181.1 ms`).
- **Arabic prefix:** `"أنا عطشان عايز أشرب مي"` → `["مية", "مياه", "مين", "ميعاده"]` (`86.8 ms`); `"أنا تعبان ومحتاج ار"` → `["أرتاح", "أريد", "أرض", "أرجع"]` (`75.2 ms`).
- **English next-word:** `"Could you please turn off the "` → `["light", "lights", "TV", "video"]` (`110.0 ms`); `"Can you pass me a glass of "` → `["water", "wine", "the", "milk"]` (`98.9 ms`).
- **English prefix:** `"I need my med"` → `["medicine", "medical", "medication", "media"]` (`39.6 ms`).
- **Mixed AR↔EN prefix:** `"عندي ميعاد مع ال doc"` → `["doctor", "documents", "doctors", "document"]` (`0.31 ms`); `"I need دواء للصد"` → `["للصداع", "للصديقي", "للصدري", "للصدر"]` (`50.1 ms`).
- **Empty & Edge Cases:** Empty buffer returns AAC starters (`ar`: `["أنا", "ممكن", "أريد", "عايز"]`; `en`: `["I", "Please", "Can", "Help"]`); invalid `user_id` (`"../bad/id"`) rejected with `HTTP 422`.

---

## 5. Personalization & Patient Isolation

- **Storage:** Thread-safe SQLite (`WAL` mode, `word_prediction/runtime_data/personalization.sqlite3`) via [store.py](../word_prediction/src/eye_assist_prediction/personalization/store.py), storing aggregated unigram/bigram/trigram counts per `user_id` (not raw conversation transcripts).
- **Verified Adaptation & Isolation:**
  - Offline benchmark: Cold `0.2500` → Learned **`1.0000`**, **`0` isolation leaks**.
  - Live API test: Teaching `step3_patient_a` `"الدكتور طارق بيزورني كل يوم"` promoted `"طارق"` to #1 on `"الدكتور "` (`source="user_history"`), while `step3_patient_b` received `["على", "محمد", "عبد", "أحمد"]` with zero leakage.

---

## 6. Model Requirements, Offline Behavior & Latency Distinction

- **Resource Footprint (`H4`):** `1,060.0 MB` disk (`word_prediction/.cache/hf_models/`, gitignored), `1,580.9 MB` total RSS on CPU, `~17.3 s` cold startup.
- **Strict Offline & Fallback:** `EYE_ASSIST_OFFLINE=1` enforces `local_files_only=True`. If `H4` weights are absent, the service automatically falls back to `lightweight(builtin_aac_only)` (`neural_loaded: false`, `0.24–0.69 ms` latency) with zero downtime.
- **API Latency vs. Full Mobile Keyboard Latency:**
  - **Measured Server-Side API Latency (`H4`, local CPU):** `P50 = 103.75 ms`, `P95 = 175.75 ms`, `Mean = 97.88 ms`.
  - **Full End-to-End Mobile Keyboard Latency (Not Yet Measured):** Will equal **Server API latency + USB/Wi-Fi network RTT + client keystroke debounce (`~100 ms`) + Flutter UI frame rendering + eye-gaze dwell-freeze synchronization**. Full mobile latency must be measured during Flutter physical-device integration.

---

## 7. Local Setup, Startup & Temporary Testing Tool Note

```powershell
# 1. One-time pinned model download (already cached on this machine)
word_prediction\.venv\Scripts\python.exe word_prediction\scripts\download_models.py --profile dual_gpt2_aragpt2

# 2. Start local FastAPI server (100% offline)
word_prediction\.venv\Scripts\python.exe word_prediction\scripts\run_server.py --host 127.0.0.1 --port 8000

# 3. Run lint & all 15 automated tests
word_prediction\.venv\Scripts\ruff.exe check --config word_prediction\pyproject.toml word_prediction
word_prediction\.venv\Scripts\pytest.exe -c word_prediction\pyproject.toml word_prediction\tests -v
```

- **Temporary Keyboard Simulator Notice:** [word_prediction/tools/keyboard_simulator.html](../word_prediction/tools/keyboard_simulator.html) is a **standalone temporary browser testing tool** for manual API evaluation. It is **not** part of the production Flutter application or the production FastAPI package.
