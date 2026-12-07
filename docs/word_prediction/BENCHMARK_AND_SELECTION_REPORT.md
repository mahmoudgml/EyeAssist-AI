# Phase 2 Empirical Benchmark & Model Selection Report

**Subsystem:** EyeAssist Phase 2 — Bilingual (Arabic & English) Context-Aware AAC Word Prediction  
**Evaluation Date:** 2026-12-07  
**Execution Mode:** Sequential isolated OS subprocesses, 100% offline (`local_files_only=True`, `trust_remote_code=False`, `use_safetensors=True`)  
**Benchmark Artifacts:** [`reports/word_prediction/`](../../reports/word_prediction/)

---

## 1. Executive Summary & Final Architectural Selection

Following the **Reuse First, Adapt Second, Build From Scratch Only When Necessary** engineering mandate, seven candidate configurations (two lexical/AAC baselines, four pretrained causal language model hybrids, and one audited remote-code Arabic-English model) were evaluated against the held-out EyeAssist bilingual AAC benchmark ([`benchmark_eval_v1.json`](../../word_prediction/data/benchmark_eval_v1.json)).

### Selected Default Architecture: `H4_dual_gpt2_aragpt2` (`EYE_ASSIST_PROFILE=dual_gpt2_aragpt2` / `auto`)

The empirical winner—and selected default production profile—is the **Hybrid Dual Specialized Causal LM + Curated AAC Lexicon + Modular Lexical Ranking + Isolated SQLite Personalization** architecture (`H4_dual_gpt2_aragpt2`), pairing:
- **English Neural Specialist:** `openai-community/gpt2` (`124M` parameters, pinned commit `607a30d783dfa663caf39e06633721c8d4cfcd7e`, **MIT License**)
- **Arabic Neural Specialist:** `aubmindlab/aragpt2-base` (`135M` parameters, pinned commit `257d7289dac3605a6cd903ff71d67a52fc5d09aa`, **Apache-2.0 License**)
- **AAC & Lexical Layer:** Curated bilingual MSA + multi-dialect (Egyptian, Levantine, Gulf, Maghrebi) AAC lexicon & bigram priors ([`aac_lexicon.py`](../../word_prediction/src/eye_assist_prediction/models/aac_lexicon.py)) + modular `LexiconProvider` ([`lexical_engine.py`](../../word_prediction/src/eye_assist_prediction/models/lexical_engine.py))
- **Automatic Zero-Downtime Fallback:** `B0_builtin_aac_only` / `B0_wordfreq_plus_aac` (`0.19–0.23 ms` P50 latency) if neural weights are absent or encounter runtime errors.

**Key Measured Advantages of `H4_dual_gpt2_aragpt2`:**
1. **Highest Overall Accuracy:** **`80.83%` `Recall@4`** (`0.8083`) and **`0.6660` `MRR@4`** across all 120 prompts—beating both single-model multilingual transformers (`Qwen2.5-0.5B` at `75.83%`, `Qwen3-0.6B-Base` at `75.83%`) and lexical-only baselines (`56.67%–59.17%`).
2. **>2× Stronger Arabic Next-Word Prediction:** **`65.00%` `Recall@4`** (`0.6500`) vs. `25.00%` (`Qwen2.5-0.5B`) and `30.00%` (`Qwen3-0.6B-Base`).
3. **Highest AAC Everyday Relevance:** **`80.00%` `Recall@4`** (`0.8000`) on medical/comfort/caregiver prompts vs. `65.00%` (`Qwen2.5-0.5B`) and `60.00%` (`Qwen3-0.6B-Base`).
4. **Real-Time Gaze-Friendly CPU Latency & Lower RAM:** **`103.75 ms` P50** (`97.88 ms` mean, `175.75 ms` P95) and **`1,580.85 MB` total RSS** on CPU—**`2.4×`–`3.7×` faster** and **`0.90–1.35 GB` lighter in RAM** than `Qwen2.5-0.5B` (`252.89 ms` P50, `2,481.25 MB` RSS) and `Qwen3-0.6B-Base` (`384.13 ms` P50, `2,926.16 MB` RSS).
5. **100% Isolated Personalization:** Raises patient-specific `Recall@4` from `0.2500` (cold) to **`1.0000`** (learned) with **`0` cross-user isolation leaks**.

For memory-constrained machines (`< 2 GB` free RAM), `H3_dual_distilgpt2_aragpt2` (`EYE_ASSIST_PROFILE=dual_distilgpt2_aragpt2`) is retained as a first-class built-in profile delivering **`78.33%` overall `Recall@4`** at **`54.03 ms` P50 latency** and **`1,419.88 MB` RSS**.

---

## 2. Benchmark Hardware & Evaluation Protocol

- **Test Machine:** Windows 11 x86_64, 12 logical Intel CPU cores, `31.85 GB` system RAM, CPU-only inference (`torch==2.15.0+cpu`, `transformers==5.26.0`, `safetensors==0.8.0`, Python `3.12.13`).
- **Process Isolation:** Every candidate was executed via [`run_single_candidate.py`](../../word_prediction/scripts/run_single_candidate.py) in its own fresh OS process with `--offline` (`local_files_only=True`) so RSS memory deltas, cold load times, and CPU caches were uncontaminated across runs.
- **Held-Out Evaluation Dataset ([`benchmark_eval_v1.json`](../../word_prediction/data/benchmark_eval_v1.json)):**
  - **120 primary prompts** divided equally into **6 slices of 20 prompts each**:
    1. `en_next_word` (20): Open-domain everyday English next-word prediction.
    2. `ar_next_word` (20): MSA + multi-dialect Arabic next-word prediction.
    3. `en_prefix` (20): Context-conditioned English mid-word prefix completion.
    4. `ar_prefix` (20): Context-conditioned Arabic mid-word prefix completion (including Hamza-dropped and dialectal prefixes).
    5. `mixed_code_switch` (20): Bilingual Arabic-English code-switched sentences (both prefix and next-word).
    6. `aac_daily` (20): Assistive communication requests (pain, thirst, breathing/posture comfort, medication, caregiver help, polite phrases) in Arabic and English.
  - **4 personalization & isolation cases:** Patient-specific names, drinks, cities, and medications tested before learning (`cold`), after learning (`learned` for `user_a`), and concurrently queried from `user_b` to verify zero cross-patient leakage (`isolation_leaks == 0`).
- **Metrics (`K = 4`, matching EyeAssist's 4-slot suggestion bar):**
  - **Soft `Recall@4` & `MRR@4`:** Counts a suggestion in top-4 as a hit under standard case-folding / Arabic orthographic equivalence (`أ/إ/آ/ا`, `ة/ه`, `ى/ي`, diacritics).
  - **Strict `Recall@4` & `MRR@4`:** Requires exact surface-form string match (modulo lowercase for English).

---

## 3. Overall Empirical Results Across All Candidates

| Candidate ID | Pretrained Model(s) & Pinned SHA | Overall `Recall@4` | Overall `MRR@4` | Strict `Recall@4` | Latency P50 / P95 (`ms`) | Mean Latency (`ms`) | Process RSS Total / Delta (`MB`) | Weights Disk (`MB`) | Cold Load (`s`) | License |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B0_builtin_aac_only`** | None (Built-in AAC lexicon + bigrams only; zero `wordfreq`) | `0.5917` | `0.5437` | `0.5333` | `0.19 / 0.39` | `0.21` | `35.26 / +1.50` | `0.00` | `< 0.05` | Apache-2.0 |
| **`B0_wordfreq_plus_aac`** | None (`wordfreq` 50k EN+AR + AAC lexicon + bigrams) | `0.5667` | `0.5340` | `0.5167` | `0.23 / 0.97` | `0.35` | `181.56 / +149.02` | `0.00`* | `2.29` | Apache-2.0 code / CC BY-SA 4.0 data |
| **`H1_qwen2_5_0_5b`** (`_v3`) | `Qwen/Qwen2.5-0.5B` (`@060db649`) | `0.7583` | `0.6569` | `0.6500` | `252.89 / 538.87` | `267.25` | `2,481.25 / +2,449.32` | `953.28` | `13.38` | Apache-2.0 |
| **`H2_qwen3_0_6b_base`** | `Qwen/Qwen3-0.6B-Base` (`@da87bfb6`) | `0.7583` | `0.6285` | `0.6500` | `384.13 / 663.07` | `413.99` | `2,926.16 / +2,894.21` | `1,147.87` | `14.18` | Apache-2.0 |
| **`H3_dual_distilgpt2_aragpt2`** (`_v3`) | `distilbert/distilgpt2` (`@2290a626`) + `aubmindlab/aragpt2-base` (`@257d7289`) | `0.7833` | `0.6444` | `0.6583` | **`54.03 / 150.99`** | **`66.41`** | **`1,419.88 / +1,387.56`** | **`873.76`** | `12.80` | Apache-2.0 + Apache-2.0 |
| **`H4_dual_gpt2_aragpt2`** *(Selected Default)* | `openai-community/gpt2` (`@607a30d7`) + `aubmindlab/aragpt2-base` (`@257d7289`) | **`0.8083`** | **`0.6660`** | **`0.6667`** | `103.75 / 175.75` | `97.88` | `1,580.85 / +1,548.99` | `1,060.00` | `17.32` | MIT + Apache-2.0 |
| **`JAIS-590m`** *(Excluded Unexecuted)* | `inceptionai/jais-family-590m` (`@b3aee823`) | *N/A (Blocked)* | *N/A* | *N/A* | *N/A* | *N/A* | *Est. >3,500* | `2,941.55` | *N/A* | Apache-2.0 (`trust_remote_code=True`) |

*\*Note: `wordfreq` frequency lists reside inside `.venv/Lib/site-packages/wordfreq/data` (~28 MB wheel); `0.00 MB` neural checkpoint disk usage in `.cache/hf_models`.*

---

## 4. Per-Slice `Recall@4` & `MRR@4` Breakdown

### 4.1 `Recall@4` by Evaluation Slice (`20` prompts per slice)

| Candidate | `en_next_word` | `ar_next_word` | `en_prefix` | `ar_prefix` | `mixed_code_switch` | `aac_daily` | **Overall (`120`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_builtin_aac_only` | `0.0500` | `0.1000` | `1.0000` | `1.0000` | `0.9000` | `0.5000` | `0.5917` |
| `B0_wordfreq_plus_aac` | `0.0500` | `0.0500` | `0.9500` | `0.9500` | `0.9000` | `0.5000` | `0.5667` |
| `H1_qwen2_5_0_5b` (`_v3`) | **`0.9500`** | `0.2500` | `0.9500` | `0.8500` | **`0.9000`** | `0.6500` | `0.7583` |
| `H2_qwen3_0_6b_base` | **`0.9500`** | `0.3000` | `0.9500` | `0.8500` | **`0.9000`** | `0.6000` | `0.7583` |
| `H3_dual_distilgpt2_aragpt2` (`_v3`) | `0.6500` | **`0.6500`** | **`1.0000`** | `0.8500` | `0.7500` | **`0.8000`** | `0.7833` |
| **`H4_dual_gpt2_aragpt2`** *(Selected)* | `0.8500` | **`0.6500`** | **`1.0000`** | `0.8500` | `0.7000` | **`0.8000`** | **`0.8083`** |

### 4.2 `MRR@4` by Evaluation Slice

| Candidate | `en_next_word` | `ar_next_word` | `en_prefix` | `ar_prefix` | `mixed_code_switch` | `aac_daily` | **Overall (`120`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_builtin_aac_only` | `0.0500` | `0.0625` | `0.9417` | `0.9667` | `0.7917` | `0.4500` | `0.5437` |
| `B0_wordfreq_plus_aac` | `0.0500` | `0.0500` | `0.9250` | `0.9500` | `0.7917` | `0.4375` | `0.5340` |
| `H1_qwen2_5_0_5b` (`_v3`) | `0.7875` | `0.2250` | `0.8917` | `0.7292` | `0.7417` | `0.5667` | `0.6569` |
| `H2_qwen3_0_6b_base` | `0.8542` | `0.1500` | `0.9250` | `0.7292` | `0.6250` | `0.4875` | `0.6285` |
| `H3_dual_distilgpt2_aragpt2` (`_v3`) | `0.5208` | **`0.5583`** | `0.9042` | **`0.7625`** | `0.5375` | **`0.5833`** | `0.6444` |
| **`H4_dual_gpt2_aragpt2`** *(Selected)* | `0.6708` | **`0.5583`** | `0.9042` | **`0.7625`** | `0.5500` | `0.5500` | **`0.6660`** |

### 4.3 Personalization Adaptation & Cross-Patient Isolation (`4` Test Scenarios)

| Candidate | Cold `Recall@4` (Before Learning) | Learned `Recall@4` (`user_a`) | Cross-User Leaks into `user_b` |
| :--- | :---: | :---: | :---: |
| `B0_builtin_aac_only` | `0.0000` | **`1.0000`** | **`0`** |
| `B0_wordfreq_plus_aac` | `0.2500` | **`1.0000`** | **`0`** |
| `H1_qwen2_5_0_5b` (`_v3`) | `0.2500` | **`1.0000`** | **`0`** |
| `H2_qwen3_0_6b_base` | `0.2500` | **`1.0000`** | **`0`** |
| `H3_dual_distilgpt2_aragpt2` (`_v3`) | `0.2500` | **`1.0000`** | **`0`** |
| **`H4_dual_gpt2_aragpt2`** | `0.2500` | **`1.0000`** | **`0`** |

---

## 5. Deep-Dive Engineering Analysis

### 5.1 Why Dual Specialized Models (`gpt2` + `aragpt2-base`) Outperformed Single Multilingual Models (`Qwen2.5` / `Qwen3`)

Before running benchmarks, `Qwen/Qwen2.5-0.5B` and `Qwen/Qwen3-0.6B-Base` appeared promising on paper as unified 29–119 language checkpoints. Actual empirical measurement uncovered two fundamental bottlenecks for bilingual Arabic-English AAC on CPU:

1. **Tokenizer Vocabulary Fragmentation on Arabic:**
   - `Qwen2.5` and `Qwen3` allocate a `151,936`-token byte-level BPE across dozens of scripts. Everyday Arabic words such as `وبركاته`, `الدواء`, `النظارة`, `الانتهاء`, and colloquial words (`تعبان`, `شوية`) fracture into **3 to 4 UTF-8 byte/subword pieces** (`وبر` + `ك` + `اته`, `الانت` + `هاء`). Even with multi-step KV-cached subword rollout, subword beam pruning caused `Qwen2.5` and `Qwen3` to score only **`0.2500`–`0.3000`** on `ar_next_word` (frequently emitting incomplete stems like `وبركات` or `الانت`).
   - By contrast, `aubmindlab/aragpt2-base` uses a **dedicated `64,000`-token Arabic BPE** where complete inflected Arabic words (including prefixed `ال...` nouns and common dialectal forms) are **single tokens**. Consequently, `aragpt2-base` achieved **`0.6500` `Recall@4`** and **`0.5583` `MRR@4`** on `ar_next_word` (**`2.6×` higher `Recall@4`** than `Qwen2.5-0.5B`) and lifted `aac_daily` from `0.6500` to **`0.8000`**.
2. **`lm_head` Projection Cost & Memory Overhead on CPU:**
   - Projecting hidden states onto Qwen's `151,936` vocabulary matrix costs `252.89 ms` (`Qwen2.5-0.5B`) to `384.13 ms` (`Qwen3-0.6B-Base`) median CPU latency (`539–663 ms` P95) and `2.48–2.93 GB` RSS.
   - `gpt2` (`50,257` vocab, `768` hidden dim) + `aragpt2-base` (`64,000` vocab, `768` hidden dim) execute only the active target language's `lm_head` per keystroke, cutting median latency to **`103.75 ms`** (`P95 = 175.75 ms`) and total RSS to **`1,580.85 MB`**.

### 5.2 Tradeoff Between `H4` (`gpt2` + `aragpt2-base`) and `H3` (`distilgpt2` + `aragpt2-base`)

- Upgrading the English specialist from 6-layer `distilgpt2` (`82M`, `H3`) to 12-layer `openai-community/gpt2` (`124M`, `H4`) increased `en_next_word` `Recall@4` by **`+20.0` percentage points** (`0.6500 -> 0.8500`) and overall `Recall@4` from `0.7833` to **`0.8083`**, at an incremental cost of `+49.7 ms` P50 latency (`54.03 ms -> 103.75 ms`), `+161 MB` RSS (`1.42 GB -> 1.58 GB`), and `+186 MB` disk (`874 MB -> 1,060 MB`).
- Because EyeAssist eye-gaze dwell selection operates on `600–1,000 ms` dwell intervals (with `~150–200 ms` saccade/fixation settling), **`103.75 ms` median latency feels instantaneous** to a gaze-typing patient while saving substantially more keystrokes through higher next-word accuracy.
- On mixed Arabic-English code-switching (`mixed_code_switch`), extracting the trailing same-script clause (`DualMonolingualCausalLM._filter_same_script_context`) yields `0.7000–0.7500` `Recall@4` (slightly below unified `Qwen2.5`'s `0.9000` when an English noun depends semantically on an earlier Arabic verb across a script boundary), which is far outweighed by the `+0.4000` gain on `ar_next_word` and `+0.1500` gain on `aac_daily`.

### 5.3 Exclusion of `inceptionai/jais-family-590m` (Decision 1 Compliance)

Per [`JAIS_REMOTE_CODE_AUDIT.md`](JAIS_REMOTE_CODE_AUDIT.md):
- Static AST and line-by-line inspection of pinned commit `b3aee8237e54f9f714c08cde4f4382590b744984` confirmed zero malicious network/shell payloads, **but** uncovered two fatal `transformers 5.x` import crashes (`ModuleNotFoundError: transformers.utils.model_parallel_utils` and `ImportError: find_pruneable_heads_and_indices`), mandatory `trust_remote_code=True` maintenance coupling, and a **`2,941.55 MB` (`~2.94 GB` FP32)** checkpoint (`2.8×` larger on disk than `H4_dual_gpt2_aragpt2`).
- `JAIS-family-590m` was **never executed** (`0` lines of remote code run) and is formally excluded from production.

### 5.4 Preserved Wrapper Iteration Artifacts (`_v1` → `_v3`)

All intermediate benchmark artifacts are preserved in [`reports/word_prediction/`](../../reports/word_prediction/) for full auditability:
- `bench_H1_qwen2_5_0_5b.json` & `bench_H3_dual_distilgpt2_aragpt2.json` (`_v1`): Initial wrapper prior to last-token-only `lm_head` slicing and complete BPE word-boundary masking (`H1` mean latency `389 ms` → `267 ms` in `_v3`; `H3` overall `R@4` `0.6917` → `0.7833` in `_v3`).
- `bench_H3_dual_distilgpt2_aragpt2_v2.json`: Added 3-step Arabic subword completion and `lm_head[:, -1:, :]` optimization (`66 ms` mean latency).
- `bench_H1_qwen2_5_0_5b_v3.json`, `bench_H2_qwen3_0_6b_base.json`, `bench_H3_dual_distilgpt2_aragpt2_v3.json`, `bench_H4_dual_gpt2_aragpt2.json`: Final standardized wrapper with exact BPE word-boundary boolean masking (`_boundary_mask`) and same-script context filtering.

---

## 6. Licensing & Third-Party Attribution Matrix

| Component | Exact Artifact / Package | License | Repository Redistribution Status |
| :--- | :--- | :--- | :--- |
| English Neural Model (Default) | `openai-community/gpt2@607a30d783dfa663caf39e06633721c8d4cfcd7e` | **MIT** | Not committed; downloaded locally via `download_models.py` |
| Arabic Neural Model (Default) | `aubmindlab/aragpt2-base@257d7289dac3605a6cd903ff71d67a52fc5d09aa` | **Apache-2.0** | Not committed; downloaded locally via `download_models.py` |
| English Neural Model (Light Alt) | `distilbert/distilgpt2@2290a62682d06624634c1f46a6ad5be0f47f38aa` | **Apache-2.0** | Not committed; downloaded locally via `download_models.py` |
| Multilingual Alt Model | `Qwen/Qwen2.5-0.5B@060db6499f32faf8b98477b0a26969ef7d8b9987` | **Apache-2.0** | Not committed; downloaded locally via `download_models.py` |
| Python Runtime Libraries | `fastapi`, `uvicorn`, `pydantic`, `torch`, `transformers`, `safetensors`, `psutil`, `lingua-language-detector` | **MIT / BSD-3 / Apache-2.0** | Installed in local `.venv` via `pyproject.toml` |
| Optional Lexical Code (`wordfreq`) | `wordfreq==3.1.1` Python library code | **Apache-2.0** | Optional extra (`pip install .[lexical]`); modular behind `LexiconProvider` |
| Optional Lexical Data (`wordfreq`) | Word-frequency tables bundled inside `wordfreq` wheel (Speer, 2022) | **CC BY-SA 4.0** | **Zero `wordfreq` data copied or redistributed in this repository.** Can be disabled via `EYE_ASSIST_PREFER_WORDFREQ=0` (`BuiltInLexiconProvider`). |
