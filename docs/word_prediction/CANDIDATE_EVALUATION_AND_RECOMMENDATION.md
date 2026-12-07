# EyeAssist Phase 2 — Candidate Investigation, Comparison & Technical Recommendation

> [!IMPORTANT]
> **Investigation Discipline ("Reuse First, Adapt Second, Build From Scratch Only When Necessary"):**
> Every candidate below was investigated for its **exact task formulation** (keyboard predictor vs. causal LM vs. masked LM vs. translation/speech model), **supported languages & Arabic dialect coverage**, **prefix & next-word capability**, **code-switching**, **size/CPU latency**, **Python integration**, **redistribution license**, and **100% local offline execution**.
> No benchmarks are fabricated: published specs and architectural estimates are labeled explicitly as **Published / Estimated**, and an empirical benchmark shootout on our local machine is planned as the first step of implementation before locking final weights.

---

## 1. Critical Distinction Across NLP Model & Engine Categories

Before comparing specific projects, we strictly separate five categories that are frequently confused in student projects:

| Category | Mathematical Objective | Next-Word Prediction? | Prefix Completion (`"I want dr..."`)? | Examples | Suitability for AAC Keyboard |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **1. Dedicated AAC / Keyboard Prediction Engines** | Combine prefix tries, n-gram backoff, phonetic/typo rules, and dynamic user history to output whole words. | **Native** (short n-gram context) | **Native** (fast trie + typo tolerance) | `Predict4All`, `Presage` (`Intel ACAT`), `Typeling` | High structurally, **if** language models, Python bindings, and permissive licenses exist. |
| **2. Pretrained Causal (Autoregressive) Base LMs** | Predict $P(t_i \mid t_1,\dots,t_{i-1})$ left-to-right over subword (BPE) tokens. | **Native** (deep full-sentence context) | **Requires adaptation** (prefix-constrained token/candidate scoring over BPE subwords) | `Qwen2.5-0.5B`, `Qwen3-0.6B`, `jais-family-590m`, `aragpt2-base`, `distilgpt2`, `xglm-564M` | **Strongest semantic context engine** when paired with a whole-word prefix filter (**use Base checkpoints, NOT Chat/Instruct!**). |
| **3. Masked Language Models (MLM / Bidirectional Encoders)** | Predict masked internal `[MASK]` subwords given left + right context (`BERT` / `RoBERTa`). | **Awkward / Partial** (appending `[MASK]` predicts only **1 WordPiece subword**, breaking multi-subword Arabic/English words!) | **Poor** (cannot naturally complete arbitrary character prefixes without expensive multi-mask loops) | `CAMeLBERT` (`camelbert-mix`), `AraBERT`, `xlm-roberta-base` | **Wrong primary architecture** for left-to-right keyboard prediction; useful only for classification/embeddings. |
| **4. Chat / Instruction-Tuned LLMs** | Fine-tuned (`SFT`/`RLHF`) to reply to user prompts as a conversational assistant. | Tries to *answer* the user's partial sentence rather than *continue* typing it! | Poor without prompt hacks; high latency (`>1B` params). | `*-Instruct` / `*-Chat` models, ChatGPT | **Wrong objective** — EyeAssist needs a keyboard predictor, not a chatbot. |
| **5. Translation & Speech Models** | Seq2Seq cross-lingual mapping (`NLLB`, `MarianMT`) or audio-to-text (`Whisper`). | **No** | **No** | `NLLB-200`, `Whisper` | **Irrelevant** to keyboard text prediction. |

---

## 2. Thorough Evaluation of Existing Open-Source Candidates

### 2.1 Existing AAC & Keyboard Prediction Engines / Lexical Libraries

| Candidate | Type & Stack | Languages & Arabic Dialect Support | Next-Word | Prefix Completion | Code-Switching (AR+EN) | Size / Est. CPU Latency | Python Integration | License & Redistribution | Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| **`Predict4All`** (`mthebaud/predict4all`) | Open-source AAC keyboard predictor ( N-gram + typo rules + user model) — **Java (JRE 1.8+)** | Framework is language-agnostic, **but official prebuilt models & error rules are French-only**. No out-of-the-box Arabic or English models. | Yes (4-gram) | Yes + typo correction | No native bilingual code-switching | `~10–30 MB` / `< 5 ms` (JVM) | **Poor** — Java library; requires running a JVM + Py4J/JPype bridge inside Python FastAPI | **Apache-2.0** (Permissive) | **Do not wrap directly** (JVM dependency + no prebuilt AR/EN models), **but adopt its proven architectural pattern** (prefix trie + context scorer + dynamic user cache). |
| **`Intel ACAT` + `Presage`** | Intel C#/.NET Windows assistive suite powered by **Presage** (C++ N-gram predictor) | Ships primarily for English/European languages; Arabic requires training custom Presage SQLite n-gram DBs from scratch. | Yes (statistical N-gram) | Yes | No | `~15–50 MB` / `< 5 ms` | **Poor / Fragile** — unmaintained legacy C++/SWIG Python 2/early-3 bindings; Windows C# focus | ACAT: Apache-2.0, **Presage engine: GPL-2.0+** *(strong copyleft!)* | **Reject direct reuse** — **GPL-2.0+** infects redistribution, C++ bindings are legacy, and purely N-gram context lacks deep semantic ranking. |
| **`Typeling`** (`scarletkc/typeling`) | Pure-Python offline n-gram typing predictor | **English only** | Yes (N-gram) | Yes + typo repair | No | Small / `< 10 ms` | Native Python | Open-source | **Insufficient alone** — English-only and statistical N-gram only. |
| **`CBoard` / `CoughDrop` / `OpenBoard`** | Open-source AAC symbol board web apps (JS/TS/Ruby) | Multilingual symbol boards (`.obf`/`.obz`), not contextual keyboard predictors | Symbol board navigation | Basic / None | N/A | Web app | Not a Python prediction engine (though **`willwade/AACConversations`** dataset is **CC BY 4.0** in 39 languages incl. `en` & `ar-SA`!) | GPL-3.0 (CBoard) / MIT (OpenBoard) / **CC BY 4.0** (`AACConversations`) | **Reuse the `willwade/AACConversations` & Keith Vertanen (`CC BY 4.0`) AAC datasets** for AAC priors & evaluation! |
| **`fast-autocomplete` + `symspellpy`** | Python Directed Word Graph (prefix + fuzzy) & Symmetric Delete spellchecker | **Unicode-ready** (works for **Arabic & English** when supplied AR/EN frequency dictionaries + Arabic normalization) | **No** (unigram frequency only) | **Excellent** (`< 1–2 ms`) | Handles either script per token | `~5–20 MB` RAM / **`< 2 ms`** | **Native Python (`pip`)** | **MIT License** (both) | **Reuse / Adapt** for the fast prefix candidate generation & 1-edit gaze-typo recovery layer! |
| **`wordfreq`** (`rspeer/wordfreq`) | Multilingual multi-source word frequency library (Wikipedia, Subtitles, Web, Twitter) | **40+ languages including `en` and `ar`** (includes conversational & **dialectal Arabic** from subtitles/social text + ligature/diacritic handling!) | **No** (unigram frequencies only) | Via prefix index built over `top_n_list('ar'/'en')` | Separate `ar` and `en` lexicons | `~15–30 MB` / `< 1 ms` lookup | **Native Python (`pip`)** | Code: **Apache-2.0**; **Data: CC BY-SA 4.0** *(ShareAlike on redistributed word lists)* | **Strong lexical frequency source** (note CC BY-SA 4.0 attribution/ShareAlike notice for data). |
| **`lingua-language-detector`** (`lingua-py`) | Short-text & mixed-text language detector | **75 languages incl. Arabic & English** (accurate even on 1–3 words) | N/A (Detector) | N/A | Detects mixed-language spans | `~20–40 MB` (when restricted to `[ARABIC, ENGLISH]`!) / `< 2 ms` | **Native Python (`pip`)** | **Apache-2.0** | **Reuse** (loaded strictly with `Language.ARABIC, Language.ENGLISH` + Unicode script rules) for fast language & code-switch detection. |

---

### 2.2 Pretrained Arabic, English & Bilingual Language Models

| Candidate Model | Model Type | Languages & Arabic Dialect Coverage | Next-Word Capability | Prefix Completion | Mixed AR-EN Code-Switching | Params / Disk Size | Est. Single-Step CPU Latency* | Python / HF Integration | License & Gating | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen/Qwen2.5-0.5B`** *(Base, NOT Instruct)* | **Causal LM** (Decoder Transformer) | **29+ languages incl. Arabic & English**. Captures MSA, modern web/conversational Arabic, and strong English. | **Strong** (full-sentence causal logits) | Via prefix-filtered vocab + candidate log-prob scoring | **Yes** — single shared `151,936`-token vocabulary across AR & EN | `~494M` (`~990 MB` BF16/FP16; `~500 MB` INT8) | `~35–95 ms` (logits pass on CPU; *to verify empirically*) | **Built into `transformers` & `optimum`/`onnxruntime`** (`trust_remote_code=False`) | **Apache-2.0** (Ungated, commercial/academic OK) | **#1 Primary Pretrained LM Candidate** — cleanest Apache-2.0 single-model bilingual + code-switching foundation. |
| **`Qwen/Qwen3-0.6B-Base`** | **Causal LM** | **100+ languages & dialects** incl. Arabic & English. | **Strong** | Via prefix-filtered vocab / candidate scoring | **Yes** (shared multilingual BPE) | `~600M` (`~1.2 GB` BF16; `~600 MB` INT8) | `~45–120 ms` (*estimated*) | Built into recent `transformers >= 4.51` | **Apache-2.0** (Ungated) | **Strong Challenger** — benchmark against `Qwen2.5-0.5B` to check if accuracy gain justifies `+20%` size/latency. |
| **`inceptionai/jais-family-590m`** *(Base)* | **Causal LM** (Dedicated AR-EN Bilingual) | **Purpose-built for Arabic (MSA + regional dialects) & English** from scratch. | **Very Strong** on Arabic + English | Via prefix-filtered vocab / candidate scoring | **Excellent** — explicitly trained on Arabic-English bilingual mix! | `~590M` (`~1.2–2.3 GB` depending on precision) | `~50–130 ms` (*estimated*) | Requires **`trust_remote_code=True`** (custom `JAISLMHeadModel`; harder ONNX export) | **Apache-2.0** (Ungated) | **#2 Bilingual Specialist Challenger** — benchmark head-to-head vs. `Qwen2.5-0.5B` on Arabic dialects & code-switching! |
| **`distilbert/distilgpt2` + `aubmindlab/aragpt2-base`** *(or `riotu-lab/ArabianGPT-0.1B`)* | **Dual Monolingual Causal LMs** (`GPT-2`) | `distilgpt2`: English (`82M`). `aragpt2-base` (`135M`): **MSA-heavy** (77 GB news/Wiki; weak on spoken dialects). | Good within single language | Via per-language vocab filter | **Weak** — two separate models/tokenizers; cannot attend across AR↔EN code-switches naturally | `82M + 135M = 217M` (`~350 MB + ~527 MB` FP32; `~230 MB` INT8 total) | **`~15–40 ms`** (fastest neural CPU option!) | Standard `GPT2LMHeadModel` (`trust_remote_code=False`, easy ONNX) | **Apache-2.0** (both ungated) | **#3 Fast Low-Resource Fallback Challenger** — include in benchmark shootout to test latency vs. dialect/code-switch trade-off. |
| **`CAMeL-Lab/camelbert-mix`** | **Masked LM (`BERT`)** | **Arabic only** — **excellent dialect coverage (MSA + Dialectal + Classical)**, **0% English**. | **Suboptimal** (`[MASK]` predicts 1 WordPiece subword, not full multi-piece words) | **Poor** | **No** (Arabic-only) | `~109M` (`~439 MB`) | `~20–45 ms` per single mask | Standard `BertForMaskedLM` | **Apache-2.0** | **Do not use as primary predictor** (MLM != causal keyboard predictor, and no English). |
| **`HuggingFaceTB/SmolLM2-135M / 360M`** | **Causal LM** | **English-centric** — lacks native Arabic pretraining & Arabic tokenizer support. | English only | English only | **No** | `135M / 360M` | `~15–60 ms` | Standard `transformers` | **Apache-2.0** | **Reject** — fails core Arabic requirement. |
| **`facebook/xglm-564M` / `bigscience/bloom-560m`** | **Causal LM** (2022 Multilingual) | Multilingual incl. EN & AR (`xglm` has only `0.74%` Arabic data). | Moderate | Via prefix filter | Moderate | `560–564M` (`~1.1–2.2 GB`) | `~50–130 ms` | Standard `transformers` | `xglm`: MIT; `bloom`: BigScience RAIL-1.0 | **Superseded** by newer Apache-2.0 `Qwen2.5-0.5B` and `jais-family-590m`. |

*\*Note: All CPU latencies above are **estimates prior to local benchmarking**. Actual P50/P95 CPU latencies on this Windows 11 workstation will be measured and reported honestly during the empirical candidate comparison.*

---

## 3. Recommended Solution Architecture: Hybrid Bilingual AAC Prediction Engine

Following the priority hierarchy (**1. Reuse → 2. Adapt Pretrained → 3. Combine Lightweight + Pretrained → 5. Custom Only for AAC Gaps**), no single off-the-shelf package satisfies all requirements alone:
- Lexical/AAC libraries (`fast-autocomplete`, `wordfreq`, `Predict4All`) lack deep bilingual & code-switching sentence context (or are Java/French/GPL).
- Raw causal LMs (`Qwen2.5-0.5B`, `jais-family-590m`) understand bilingual sentence context deeply, **but** operate on subword BPE tokens, default to generic web text frequencies (news/code) instead of everyday AAC needs, and do not store isolated per-patient writing history.

Therefore, the strongest, most maintainable solution is a **Hybrid Bilingual AAC Engine** combining **reused permissive open-source components** with a thin AAC fusion & personalization layer:

```mermaid
flowchart TD
    REQ["PredictRequest\n{text, cursor_position?, language_hint?, user_id?, k=4}"] --> LD["1. Script, Language & Code-Switch Analyzer\nUnicode AR/EN script scan + Lingua (Apache-2.0)\n+ Arabic soft normalization (Harakat/Tatweel/Alef-tolerant matching)"]

    LD --> MODE{"2. Input State?"}
    MODE -- "Empty Buffer ('')" --> STARTER["AAC Starter Bank + User Top Starters\n(AR & EN everyday openers: 'أنا', 'أريد', 'ممكن' / 'I', 'Please', 'Can', 'Help')"]
    MODE -- "Prefix Active ('أنا مح...' / 'I ne...')" --> PREF["3A. Fast Prefix & Typo Candidate Retriever (<3ms)\nBilingual Lexicon (wordfreq + AAC phrases) +\n1-edit gaze-typo tolerance (SymSpell/Trie)"]
    MODE -- "Next Word ('أنا عايز أشرب ' / 'I want to ')" --> NEXT["3B. Next-Word Candidate Pool\nPretrained Causal Base LM top-M whole-word continuations\n+ User N-gram history + AAC domain bigrams/trigrams"]

    PREF --> LM["4. Context-Aware Pretrained Causal LM Scorer\n(Primary: Qwen2.5-0.5B Base — benchmarked vs Jais-590m & AraGPT2+DistilGPT2)\nSingle cached forward pass scores candidates in full AR/EN/mixed context"]
    NEXT --> LM

    STARTER --> RANK["5. AAC Relevance & Personalization Reranker\nScore = w_lm * logP_LM + w_aac * AAC_Utility + w_user * UserHistory(user_id) + w_freq * Prior\nFilter stop-junk/artifacts/profanity, deduplicate, preserve natural casing/orthography"]
    LM --> RANK

    RANK --> OUT["PredictResponse (Top 4 Suggestions)\n{suggestions[4], detected_language, mode, replace_length, latency_ms}"]
```

### How Key Technical Challenges Are Solved Cleanly

1. **Subword (BPE) → Whole-Word Prediction Without Slow Text Generation:**
   - Instead of calling slow multi-token `model.generate()` (chatbot behavior!), we run **one forward pass** over the context to obtain next-token log-probabilities (with KV-cache / LRU prefix caching across consecutive keystrokes):
     - **During prefix completion (`"I want to dr"`):** The fast prefix retriever (`< 2 ms`) proposes valid whole words matching `"dr"` (including multi-dialect Arabic forms when typing Arabic), and the causal LM + AAC/user priors rank those candidates in context! For short prefixes where a single BPE token completes the word, direct token log-probabilities score hundreds of candidates in `< 1 ms` after the single transformer pass.
     - **During next-word prediction (`"I want to "` or `"أنا حاسس "`):** A shallow constrained beam (`width = 8–12`, stopping at whitespace/punctuation, max `2–3` subwords) assembles complete, valid Arabic or English words from the causal LM's distribution and merges them with AAC conversational phrases and the patient's personal N-gram history.
2. **Dialect-Inclusive Arabic (Without Restricting to One Dialect):**
   - **No rigid MSA spell-rejection:** Colloquial Egyptian (`عايز`, `محتاج`, `دلوقتي`, `امبارح`), Levantine (`بدي`, `هلق`, `كتير`), Gulf (`أبي`, `الحين`, `وايد`), and Maghrebi (`بغيت`, `دابا`) words come naturally from conversational web/subtitle lexicons (`wordfreq` Arabic + curated multi-dialect AAC everyday vocabulary) AND from the patient's own `user_id` personalization store!
   - **Soft Arabic prefix matching:** Typing `احمد` matches `أحمد`, typing `ميه` / `مية` matches both `مية` and `مياه`, and optional *Tashkeel* / *Tatweel* (`ـ`) are ignored during matching while clean natural spelling is returned.
3. **Mixed Arabic-English (Code-Switching) Handling:**
   - With a unified bilingual/multilingual causal LM (`Qwen2.5-0.5B` or `jais-family-590m`), a context like `"عندي ميعاد مع ال doctor "` or `"I want عصير "` stays in **one shared token stream**—no context is lost when switching scripts!
   - Active prefix script always determines completion language (`"أنا في ال hos"` immediately completes English `"hospital"`), while `language_hint` (`"ar"` / `"en"` / `"auto"`) lets the Flutter keyboard tell the API which keyboard layout the user currently has open when standing at a space boundary!
4. **AAC-Specific Everyday Communication Relevance:**
   - Generic web models over-predict journalistic words (`"said"`, `"according"`, `"وقال"`, `"الحكومة"`).
   - We include a structured, permissively licensed (`CC BY 4.0` + project-authored) **Bilingual AAC Core Communication Bank** across all 6 required categories:
     1. *Needs & requests* (`I need`, `Please help`, `أحتاج`, `ممكن مساعدة`, `لو سمحت`)
     2. *Feelings & emotions* (`tired`, `in pain`, `happy`, `anxious`, `تعبان`, `أشعر بألم`, `مبسوط`)
     3. *Daily activities* (`sleep`, `sit up`, `go outside`, `watch`, `أنام`, `أقعد`, `أخرج`)
     4. *Common questions & responses* (`yes`, `no`, `thank you`, `what time`, `نعم`, `لا`, `شكراً`, `إمتى`)
     5. *Food, drink, comfort & assistance* (`water`, `medicine`, `pillow`, `cold`, `bathroom`, `مياه`, `دواء`, `مخدة`, `حمام`, `بردان`)
     6. *Frequently used personal phrases* (starter templates + dynamic per-patient learned phrases).
5. **Isolated Per-Patient Personalization (.NET Backend Ready):**
   - Partitioned strictly by `user_id`. Stores exponentially decayed unigram, bigram, and trigram counts locally in SQLite (with JSON import/export endpoints so the `.NET` Backend can optionally hydrate or back up a patient's profile in SQL Server/PostgreSQL later without changing the AI engine).

---

## 4. Planned Empirical Candidate Benchmark (Before Finalizing Default Model)

Before locking the default neural backbone in Step 4/5, we will build an automated benchmark harness (`word_prediction/src/eye_assist_prediction/evaluation/`) and evaluate **4 concrete configurations** on a documented, reproducible **6-slice Evaluation Benchmark Dataset**:

### 4.1 Evaluation Dataset Slices & Licensing
1. **English AAC Daily Communication (`CC BY 4.0`):** Sampled from Keith Vertanen's AAC Conversational Corpus & `willwade/AACConversations` (`en`) + curated daily needs/comfort/feelings prompts.
2. **Arabic AAC Daily Communication (MSA + Multi-Dialect, `CC BY 4.0` + Project-Authored):** Sampled from `willwade/AACConversations` (`ar`) + natural MSA, Egyptian, Levantine, and Gulf everyday assistive requests.
3. **English General Conversational Next-Word & Prefix Completion (`1, 2, 3` chars).**
4. **Arabic General Conversational Next-Word & Prefix Completion (`1, 2, 3` chars, with/without Hamza variants).**
5. **Mixed Arabic-English Code-Switching Sentences** (AR→EN and EN→AR mid-sentence switches).
6. **Personalization Adaptation Slice** (measuring `Recall@4` & `MRR` before vs. after learning 10 patient-specific sentences containing caregiver names and recurring needs).

### 4.2 Shortlisted Candidates to Benchmark Empirically
1. **Baseline B0 — Fast Lexical + N-Gram + AAC Priors Only (Zero Neural LM):** Measures floor latency (`< 5 ms`), tiny RAM (`~30 MB`), and exact value added by neural models.
2. **Candidate H1 (Recommended Default) — Hybrid + `Qwen/Qwen2.5-0.5B` (FP32 / INT8 CPU):** Apache-2.0, ungated, native `transformers`.
3. **Candidate H2 — Hybrid + `inceptionai/jais-family-590m`:** Apache-2.0, dedicated Arabic (MSA + dialects) + English causal LM.
4. **Candidate H3 — Hybrid + Dual Monolingual (`distilgpt2` + `aubmindlab/aragpt2-base`):** Apache-2.0, lightweight (`217M` combined) baseline.

**Metrics Reported Honestly:** `Recall@4` (overall & per slice), `MRR`, P50 & P95 CPU latency (ms), disk footprint (MB), peak RSS RAM (MB), code-switching accuracy, and qualitative AAC relevance audit.

---

## 5. Proposed FastAPI REST Contract (Preview for Flutter & .NET Teams)

Base URL (local dev): `http://127.0.0.1:8000` (or `http://0.0.0.0:8000` for LAN mobile testing; interactive Swagger UI at `/docs`).

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/api/v1/health` | `GET` | Liveness, active model ID, loaded languages (`["ar", "en"]`), readiness status, uptime. |
| `/api/v1/predict` | `POST` | Returns `K` (default `4`) context-aware suggestions (prefix completion or next-word) with language detection & replacement metadata. |
| `/api/v1/personalization/learn` | `POST` | Records a committed word or spoken sentence for an isolated `user_id` (`200 OK`). |
| `/api/v1/personalization/{user_id}` | `GET` / `PUT` / `DELETE` | Export, import/hydrate (for `.NET` Backend sync), or wipe a single patient's learned profile. |

### Example Request (`POST /api/v1/predict`)
```json
{
  "text": "لو سمحت أنا محتاج ",
  "cursor_position": null,
  "max_suggestions": 4,
  "language_hint": "auto",
  "user_id": "patient_001"
}
```

### Example Response (`200 OK`)
```json
{
  "suggestions": [
    {
      "text": "مساعدة",
      "insert_text": "مساعدة ",
      "replace_length": 0,
      "kind": "next_word",
      "language": "ar",
      "score": 0.914
    },
    {
      "text": "مياه",
      "insert_text": "مياه ",
      "replace_length": 0,
      "kind": "next_word",
      "language": "ar",
      "score": 0.872
    },
    {
      "text": "دواء",
      "insert_text": "دواء ",
      "replace_length": 0,
      "kind": "next_word",
      "language": "ar",
      "score": 0.819
    },
    {
      "text": "أرتاح",
      "insert_text": "أرتاح ",
      "replace_length": 0,
      "kind": "next_word",
      "language": "ar",
      "score": 0.785
    }
  ],
  "detected_language": "ar",
  "prediction_mode": "next_word",
  "active_prefix": "",
  "latency_ms": 42.6,
  "model_id": "hybrid-qwen2.5-0.5b"
}
```

### Local Networking Architecture (Physical Phone ↔ Developer PC)
Will be documented step-by-step in handoff guides:
- Bind Uvicorn to `--host 0.0.0.0 --port 8000` with Windows Firewall inbound rule on TCP `8000`.
- **Android Emulator:** `http://10.0.2.2:8000`
- **iOS Simulator / Local `.NET` Backend:** `http://127.0.0.1:8000`
- **Physical Android / iOS Device on Same Wi-Fi:** `http://<DEV_PC_LAN_IP>:8000` (or USB `adb reverse tcp:8000 tcp:8000` on Android so `http://127.0.0.1:8000` works reliably even on restricted university/hospital Wi-Fi!).

---

## 6. Expected Dependencies, Resource Requirements & Known Limitations

### Expected Python Dependencies (`word_prediction/pyproject.toml`)
- **Core Engine:** `torch` (CPU wheel), `transformers`, `safetensors`, `lingua-language-detector` (Apache-2.0), `symspellpy` (MIT) or lightweight built-in prefix/fuzzy trie, `wordfreq` (Apache-2.0 code / CC BY-SA 4.0 data — *see Decision #2 below*).
- **API Layer:** `fastapi`, `uvicorn[standard]`, `pydantic>=2.0`.
- **Dev & Testing:** `pytest`, `httpx` (for FastAPI `TestClient`), `ruff`, `psutil` (for exact RSS memory measurement).

### Expected Local Machine Resource Footprint
- **Disk:** `~1.0–1.5 GB` for primary model cache (downloaded once to local Hugging Face cache / `models/` folder; runs 100% offline thereafter).
- **RAM:** `~1.1–1.8 GB` RSS with `Qwen2.5-0.5B` loaded in CPU memory (`~120 MB` if running in lightweight lexical/N-gram mode).
- **CPU Latency Goal:** `< 15 ms` in lexical/N-gram mode; target `< 60–120 ms` on CPU in full neural hybrid mode (with automatic timeout/fallback to the `< 5 ms` lexical+AAC layer so the API never stalls!).

### Honest Limitations
1. Sub-1B pretrained models have weaker coverage of rare regional slang than multi-billion-parameter LLMs; our multi-dialect lexicon + per-patient personalization mitigates this over time for recurring user words.
2. First cold-start model load takes a few seconds on service startup (solved via FastAPI `lifespan` pre-warming + `/api/v1/health` readiness flag).
3. Real assistive typing speed improvement (`WPM` / `Keystroke Savings Rate`) on physical phones still requires end-to-end testing once Flutter integrates the 4-slot suggestion bar.

---

## 7. Step-by-Step Implementation Plan (Awaiting Approval)

1. **Step 4A — Package & Evaluation Benchmark Setup (`word_prediction/`):** Scaffold independent package, assemble licensed 6-slice benchmark dataset (EN/AR next-word, EN/AR prefix, mixed code-switching, AAC daily scenarios), and implement `Recall@4`, `MRR`, latency, and RAM evaluators.
2. **Step 4B — Build Reused Lexical, Arabic/English Normalizer, AAC Bank & Personalization Core:** Implement script/language detector, soft Arabic normalizer, fast bilingual prefix/typo retriever, 6-domain AAC communication priors, and isolated SQLite/JSON `PersonalizationStore`.
3. **Step 4C — Pretrained Causal LM Adapter & Empirical Candidate Shootout:** Benchmark **B0 (Lexical+N-gram)** vs. **H1 (`Qwen2.5-0.5B`)** vs. **H2 (`jais-family-590m`)** (and **H3** if needed) on our machine; select the winning default model strictly from measured `Recall@4`, `MRR`, latency, and RAM, and save the full benchmark report under `reports/word_prediction/`.
4. **Step 4D — Decoupled FastAPI REST Service & Optional Docker Setup:** Implement `/api/v1/predict`, `/api/v1/personalization/*`, `/api/v1/health`, Pydantic validation, CORS, OpenAPI/Swagger examples, `Dockerfile`, and `docker-compose.yml`.
5. **Step 5 — Automated & Live Local API Testing:** Run `ruff`, `pytest` (unit + multilingual + code-switching + personalization isolation + FastAPI `TestClient`), and live `uvicorn` HTTP smoke & latency tests, while verifying Phase 1 files remain 100% untouched.
6. **Step 6 — Complete Documentation & Team Handoff (`docs/word_prediction/`):** Write setup/execution guide, API contract reference, `.NET` `HttpClient` C# integration example, Flutter `Dart` integration example (with dwell-freeze & LAN/`adb reverse` networking guide), evaluation report, and DevOps handoff guide.
