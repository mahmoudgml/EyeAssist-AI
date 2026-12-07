# EyeAssist AI — Testing & Benchmark Report

**Last Verified:** 2026-12-07  
**Hardware:** Windows 11 x86_64, 12 logical Intel CPU cores, `31.85 GB` RAM (CPU-only inference)

---

## 1. Consolidated Automated Test & Lint Status

| Subsystem | Test / Lint Suite | Status | Exact Result |
| :--- | :--- | :---: | :--- |
| **Phase 1 (Python)** | `ruff check python_prototype` | **PASS** | `0` issues |
| **Phase 1 (Python)** | `pytest python_prototype/tests -q` | **PASS** | **`36 / 36` passed** (feature engineering, Ridge, One-Euro, blink pipeline, posture/recovery, jitter/saccades, golden parity, end-to-end) |
| **Phase 2 (Python)** | `ruff check --config word_prediction/pyproject.toml word_prediction` | **PASS** | `0` issues |
| **Phase 2 (Python)** | `pytest -c word_prediction/pyproject.toml word_prediction/tests -v` | **PASS** | **`15 / 15` passed** (Arabic normalization, buffer math, AAC multi-dialect, neural fallback, SQLite isolation, offline `H4` loading, FastAPI endpoints) |
| **Phase 2 (Live HTTP)** | Local `uvicorn` HTTP smoke test (`127.0.0.1:8011`, offline) | **PASS** | `/api/v1/health`, `/docs`, `/openapi.json`, `/api/v1/predict` (AR, EN, Mixed), and `/api/v1/personalization/*` CRUD + isolation all `200 OK` |
| **Phase 1 (Flutter)** | `flutter analyze` & `flutter test` (`gaze_engine_test.dart`, `golden_parity_test.dart`) | **BLOCKED / PENDING** | Flutter SDK not installed on this machine; code-audited only. |
| **Phase 1 (Mobile)** | Physical Android & iOS camera/gaze validation | **PENDING** | Requires physical mobile devices + host Flutter app. |
| **Phase 2 (External)** | Flutter UI wiring, `.NET` `HttpClient` build, `docker compose build` | **PENDING** | Code-authored handoff artifacts; pending external team toolchains. |

---

## 2. Phase 1 Webcam Evaluation History (Runs #1–#5)

All 5 historical webcam evaluation runs are preserved under [reports/](../reports/):
- **Run #1 (`run1_baseline`):** Initial baseline with `headPitch` (identified jaw-movement drift and blink cursor drops).
- **Run #2 (`run2_improved`):** Upgraded to Schema v3 (removed `headPitch`, added `faceCenterX/Y`, scale-floored Ridge).
- **Run #3 (`run3_jitter`):** Tuned One-Euro filter (`0.45 Hz / 0.35`) and blink-onset freeze (`2-frame / 15 ms` recovery); added `fixationStability` telemetry and `blink_trace.csv`.
- **Run #4 (`run4_clean_eval`) & Run #5 (`run5_reproducibility`):** Clean 12-point unseen-target evaluation confirming reproducibility across separate sessions.

*(See [docs/gaze_tracking/EXPERIMENT_HISTORY.md](gaze_tracking/EXPERIMENT_HISTORY.md) for full Run #1–#5 tables.)*

---

## 3. Phase 2 Word Prediction Benchmark Results

### 3.1 Methodology
- **Dataset:** [word_prediction/data/benchmark_eval_v1.json](../word_prediction/data/benchmark_eval_v1.json) — `120` held-out prompts (`20` each across `en_next_word`, `ar_next_word`, `en_prefix`, `ar_prefix`, `mixed_code_switch`, `aac_daily`) + `4` personalization/isolation scenarios.
- **Isolation:** Each candidate ran in a fresh OS subprocess (`--offline`, `local_files_only=True`, `K = 4`).

### 3.2 Overall & Per-Slice Results (`Recall@4`, `MRR@4`, Latency, Memory)

| Candidate | Overall `R@4` | Overall `MRR@4` | `en_nw` | `ar_nw` | `en_pr` | `ar_pr` | `mixed` (`R@4 / MRR`) | `aac` | P50 / P95 (`ms`) | RSS (`MB`) | Disk (`MB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_builtin_aac_only` | `0.5917` | `0.5437` | `0.05` | `0.10` | `1.00` | `1.00` | `0.90 / 0.79` | `0.50` | `0.19 / 0.39` | `35.3` | `0.0` |
| `B0_wordfreq_plus_aac` | `0.5667` | `0.5340` | `0.05` | `0.05` | `0.95` | `0.95` | `0.90 / 0.79` | `0.50` | `0.23 / 0.97` | `181.6` | `0.0` |
| `H1_qwen2_5_0_5b` (`_v3`) | `0.7583` | `0.6569` | **`0.95`** | `0.25` | `0.95` | `0.85` | **`0.90 / 0.74`** | `0.65` | `252.9 / 538.9` | `2,481.3` | `953.3` |
| `H2_qwen3_0_6b_base` | `0.7583` | `0.6285` | **`0.95`** | `0.30` | `0.95` | `0.85` | `0.90 / 0.63` | `0.60` | `384.1 / 663.1` | `2,926.2` | `1,147.9` |
| `H3_dual_distilgpt2_aragpt2` (`_v3`) | `0.7833` | `0.6444` | `0.65` | **`0.65`** | **`1.00`** | `0.85` | `0.75 / 0.54` | **`0.80`** | **`54.0 / 151.0`** | **`1,419.9`** | **`873.8`** |
| **`H4_dual_gpt2_aragpt2`** *(Selected)* | **`0.8083`** | **`0.6660`** | `0.85` | **`0.65`** | **`1.00`** | `0.85` | **`0.70 / 0.55`** | **`0.80`** | `103.8 / 175.8` | `1,580.9` | `1,060.0` |

- **Personalization (All 6 Candidates):** Cold `0.00–0.25` → Learned **`1.0000`**, with **`0` cross-user isolation leaks**.
- **`H4` Selection Rationale:** `H4_dual_gpt2_aragpt2` achieved the highest overall `Recall@4` (`80.83%`) and `MRR@4` (`0.6660`), **`2.6×` higher Arabic next-word `Recall@4`** than `Qwen2.5-0.5B` (`0.65` vs `0.25`) due to `aragpt2-base`'s dedicated `64k` Arabic BPE, **`0.80` on `aac_daily`**, and **`2.4×–3.7×` lower CPU latency** (`103.8 ms` P50) with `~0.9–1.35 GB` less RAM.
- **`JAIS-family-590m` Exclusion:** Audited statically (`0` lines executed) and excluded due to `transformers 5.x` `ImportError`/`ModuleNotFoundError` crashes, `trust_remote_code=True` risk, and `2.94 GB` FP32 size ([JAIS_REMOTE_CODE_AUDIT.md](word_prediction/JAIS_REMOTE_CODE_AUDIT.md)).
