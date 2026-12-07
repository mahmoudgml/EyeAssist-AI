# EyeAssist Phase 2 — Implementation, Benchmark & Verification Report

**Updated:** 2026-12-07  
**Phase 1 Gaze Tracking Status:** **Untouched / Verified Frozen** (`0` files modified in `python_prototype/`, `flutter_plugin/eye_assist_gaze/`, `shared/`, or `reports/run1_baseline`–`run5_reproducibility`; `36/36` Phase 1 `pytest` tests passing).

---

## 1. Completed Stages & Verification Matrix

| Stage | Description | Status | Verification Evidence |
| :---: | :--- | :---: | :--- |
| **0** | Phase 2 isolated Python `3.12.13` environment (`word_prediction/.venv`) & dependencies | **VERIFIED** | `ruff check`: `0` errors (`torch 2.15.0+cpu`, `transformers 5.26.0`, `fastapi 0.165.2`, `uvicorn 0.55.0`, `pydantic 2.14.4`, `wordfreq 3.1.1`, `lingua-language-detector 2.2.0`, `pytest 9.2.0`). |
| **1** | Representative 6-slice licensed evaluation dataset (`120` held-out prompts + `4` isolation cases) & evaluator | **VERIFIED** | [`benchmark_eval_v1.json`](../../word_prediction/data/benchmark_eval_v1.json) + [`benchmark.py`](../../word_prediction/src/eye_assist_prediction/evaluation/benchmark.py). |
| **2** | Modular lexical engine, soft-Arabic normalizer, 6-domain AAC bank & isolated SQLite personalization + baselines | **VERIFIED** | [`bench_B0_builtin_aac_only.json`](../../reports/word_prediction/bench_B0_builtin_aac_only.json) & [`bench_B0_wordfreq_plus_aac.json`](../../reports/word_prediction/bench_B0_wordfreq_plus_aac.json). |
| **3A** | Static remote-code security & compatibility audit of `inceptionai/jais-family-590m` | **COMPLETE (EXCLUDED UNEXECUTED)** | [`JAIS_REMOTE_CODE_AUDIT.md`](JAIS_REMOTE_CODE_AUDIT.md): SHA `b3aee8237e54f9f714c08cde4f4382590b744984` inspected line-by-line + AST (`0` lines executed). Excluded due to `transformers 5.x` `ImportError`/`ModuleNotFoundError`, `trust_remote_code=True` burden, and `2.94 GB` FP32 size. |
| **3B** | Sequential offline benchmarks of safe `trust_remote_code=False` pretrained models (`Qwen2.5-0.5B`, `Qwen3-0.6B-Base`, `distilgpt2 + aragpt2-base`, `gpt2 + aragpt2-base`) | **VERIFIED** | Saved in [`reports/word_prediction/`](../../reports/word_prediction/). Empirical winner: **`H4_dual_gpt2_aragpt2`** (`Recall@4 = 0.8083`, `MRR@4 = 0.6660`, `P50 = 103.75 ms`, `RSS = 1,580.85 MB`). |
| **4–6** | Default registry selection, FastAPI REST API, OpenAPI/Swagger, `Dockerfile` & `docker-compose.yml` | **VERIFIED** | [`registry.py`](../../word_prediction/src/eye_assist_prediction/models/registry.py), [`app.py`](../../word_prediction/src/eye_assist_prediction/api/app.py), [`Dockerfile`](../../word_prediction/Dockerfile), [`docker-compose.yml`](../../word_prediction/docker-compose.yml). |
| **7** | Automated `ruff` lint, `pytest` suite (`15/15`), and live `uvicorn` HTTP smoke test | **VERIFIED** | `ruff check`: `0` issues; `pytest`: `15/15` passed (including offline `dual_gpt2_aragpt2` loading & FastAPI endpoints); live `uvicorn` HTTP endpoints verified offline. |
| **8** | Complete documentation, license/attribution notices (`wordfreq` Apache-2.0 code vs. CC BY-SA 4.0 data), and `.NET` / Flutter / DevOps handoff guides | **VERIFIED** | [`BENCHMARK_AND_SELECTION_REPORT.md`](BENCHMARK_AND_SELECTION_REPORT.md), [`API_AND_INTEGRATION_GUIDE.md`](API_AND_INTEGRATION_GUIDE.md), [`word_prediction/README.md`](../../word_prediction/README.md). |

---

## 2. Final Benchmark Summary (`120` Held-Out Prompts, `K = 4`, Offline CPU)

| Candidate | Overall `R@4` | Overall `MRR@4` | `en_nw` `R@4` | `ar_nw` `R@4` | `en_pr` `R@4` | `ar_pr` `R@4` | `mixed` `R@4` | `aac` `R@4` | P50 / P95 (`ms`) | RSS (`MB`) | Disk (`MB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_builtin_aac_only` | `0.5917` | `0.5437` | `0.05` | `0.10` | `1.00` | `1.00` | `0.90` | `0.50` | `0.19 / 0.39` | `35.3` | `0.0` |
| `B0_wordfreq_plus_aac` | `0.5667` | `0.5340` | `0.05` | `0.05` | `0.95` | `0.95` | `0.90` | `0.50` | `0.23 / 0.97` | `181.6` | `0.0` |
| `H1_qwen2_5_0_5b` (`_v3`) | `0.7583` | `0.6569` | `0.95` | `0.25` | `0.95` | `0.85` | `0.90` | `0.65` | `252.9 / 538.9` | `2,481.3` | `953.3` |
| `H2_qwen3_0_6b_base` | `0.7583` | `0.6285` | `0.95` | `0.30` | `0.95` | `0.85` | `0.90` | `0.60` | `384.1 / 663.1` | `2,926.2` | `1,147.9` |
| `H3_dual_distilgpt2_aragpt2` (`_v3`) | `0.7833` | `0.6444` | `0.65` | `0.65` | `1.00` | `0.85` | `0.75` | `0.80` | `54.0 / 151.0` | `1,419.9` | `873.8` |
| **`H4_dual_gpt2_aragpt2` (Selected)** | **`0.8083`** | **`0.6660`** | **`0.85`** | **`0.65`** | **`1.00`** | **`0.85`** | **`0.70`** | **`0.80`** | **`103.8 / 175.8`** | **`1,580.9`** | **`1,060.0`** |

*(Personalization achieved `1.0000` learned `Recall@4` across all 6 candidates with `0` cross-user isolation leaks.)*

---

## 3. Reproducible Commands

```powershell
# 1. Lint & Automated Tests (15 tests)
word_prediction\.venv\Scripts\ruff.exe check --config word_prediction\pyproject.toml word_prediction
word_prediction\.venv\Scripts\pytest.exe -c word_prediction\pyproject.toml word_prediction\tests -v

# 2. Download Pinned Default Checkpoints Once (if setting up a fresh machine)
word_prediction\.venv\Scripts\python.exe word_prediction\scripts\download_models.py --profile dual_gpt2_aragpt2

# 3. Re-run Offline Subprocess Benchmark
word_prediction\.venv\Scripts\python.exe word_prediction\scripts\run_single_candidate.py --candidate H4_dual_gpt2_aragpt2 --offline

# 4. Launch Local FastAPI Server
word_prediction\.venv\Scripts\python.exe word_prediction\scripts\run_server.py --host 0.0.0.0 --port 8000
```
