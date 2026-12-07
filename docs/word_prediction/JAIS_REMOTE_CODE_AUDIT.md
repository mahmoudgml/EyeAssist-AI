# Security & Maintenance Audit: `inceptionai/jais-family-590m` Remote Code

- **Audited Repository:** `inceptionai/jais-family-590m`
- **Pinned Commit SHA Audited:** `b3aee8237e54f9f714c08cde4f4382590b744984`
- **License:** Apache-2.0 (`gated: false`)
- **Audit Method:** Plain-text download via `huggingface_hub.hf_hub_download` (`word_prediction/scripts/inspect_hf_models.py`) into `word_prediction/.cache/jais_code_audit/` followed by full line-by-line inspection (`configuration_jais.py`: 196 lines; `modeling_jais.py`: 1,600 lines; `config.json`: 42 lines; `tokenizer_config.json`: 9 lines) and Python `ast` security scanning.
- **Remote Code Execution Status:** **NOT EXECUTED** (`0` lines of JAIS remote code have been imported or executed).

---

## 1. Security Findings (Static Line-by-Line & AST Review)

**Result: Benign Modeling Code (No Malicious Payload Detected at Audited SHA)**

1. **Files requiring `trust_remote_code=True`:**
   - `config.json` maps `AutoConfig` → `configuration_jais.JAISConfig` and `AutoModelForCausalLM` → `modeling_jais.JAISLMHeadModel`.
   - `tokenizer_config.json` uses standard `PreTrainedTokenizerFast` (no custom Python tokenizer code).
2. **AST scan for dangerous primitives across all 1,796 lines of Python:**
   - **Zero** dynamic execution calls (`eval`, `exec`, `compile`, `__import__`, `importlib`).
   - **Zero** process/shell calls (`subprocess`, `os.system`, `os.popen`, `os.spawn*`).
   - **Zero** network/socket calls (`socket`, `urllib`, `requests`, `http`, `ftplib`).
   - **Zero** unsafe deserialization or filesystem mutation calls (`pickle`, `marshal`, `shelve`, `shutil.rmtree`, `os.remove`, `open`).
   - The single `import os` (`modeling_jais.py` line 20) is used only at line 129 (`os.path.abspath(jais_checkpoint_path)`) inside `load_tf_weights_in_jais`, an unused TensorFlow-checkpoint conversion helper.
3. **Supply-chain note:** Because Hugging Face `trust_remote_code=True` executes repository Python on `from_pretrained()`, unpinned loading (`revision="main"`) would expose future users to upstream branch tampering unless strictly locked to commit SHA `b3aee8237e54f9f714c08cde4f4382590b744984`.

---

## 2. Dependency, Compatibility & Resource Findings (Critical Maintenance Blockers)

While the audited Python files are non-malicious, static compatibility testing against our Phase 2 environment (`torch==2.15.0+cpu`, `transformers==5.26.0`) uncovered **three concrete engineering blockers**:

### Blocker A — Hard `ImportError` / `ModuleNotFoundError` on `transformers 5.x`
`modeling_jais.py` targets legacy `transformers 4.40.1` (`"transformers_version": "4.40.1"` in `config.json`) and crashes immediately on import under `transformers 5.x`:
1. **Line 45:**
   ```python
   from transformers.utils.model_parallel_utils import assert_device_map, get_device_map
   ```
   → Fails with `ModuleNotFoundError: No module named 'transformers.utils.model_parallel_utils'` (deprecated and removed in Transformers v5, as noted in JAIS's own deprecation warnings at lines 792 and 1093).
2. **Line 38:**
   ```python
   from transformers.pytorch_utils import Conv1D, find_pruneable_heads_and_indices, prune_conv1d_layer
   ```
   → Fails with `ImportError: cannot import name 'find_pruneable_heads_and_indices' from 'transformers.pytorch_utils'`.
3. **Additional legacy API debt:** Uses deprecated `from torch.cuda.amp import autocast` (line 26) and returns legacy raw tuple `past_key_values` (`Tuple[Tuple[Tensor]]`) rather than Transformers v5 `Cache` / `DynamicCache` objects.

### Blocker B — Uncompressed `2.94 GB` FP32 Checkpoint Footprint (`3.1×` Larger Than `Qwen2.5-0.5B`)
From `repo_manifest.json` (queried directly from Hugging Face Hub metadata):
- `inceptionai/jais-family-590m` (`model-00001-of-00001.safetensors`, `"torch_dtype": "float32"`): **`2,941.55 MB` (~2.94 GB)** on disk and **`>3.1 GB` RSS RAM** to load.
- Compare against native `transformers` candidates (`trust_remote_code=False`):
  - `Qwen/Qwen2.5-0.5B`: **`942.32 MB`** (`3.1×` smaller, zero remote code)
  - `Qwen/Qwen3-0.6B-Base`: **`1,136.91 MB`** (`2.6×` smaller, zero remote code)
  - `distilbert/distilgpt2` + `aubmindlab/aragpt2-base`: **`336.48 MB + 526.98 MB = 863.46 MB`** (`3.4×` smaller, zero remote code)

### Blocker C — Downgrading `transformers` Breaks Newer Native Models
Running `jais-family-590m` unmodified would require downgrading `transformers` to `4.40–4.49`, which degrades or drops native support for newer built-in models (`Qwen3`) and forces every developer, `.NET`/DevOps container, and future maintainer to enable `trust_remote_code=True` on legacy unmaintained modeling scripts.

---

## 3. Audit Verdict & Recommendation

Per **Decision 1** (*"Do not execute unreviewed remote code. If its security or maintenance risks outweigh its measured benefits, exclude it from the final implementation and document why"*):

1. **Do NOT execute `jais-family-590m` remote code by default** — it cannot even import on `transformers 5.26.0` without either downgrading the entire environment to legacy `transformers 4.x` or maintaining a forked local copy of Core42's 1,600-line `modeling_jais.py`, while requiring a `2.94 GB` download and `trust_remote_code=True`.
2. **Exclude `inceptionai/jais-family-590m` from the production implementation** unless native `trust_remote_code=False` models (`Qwen2.5-0.5B`, `Qwen3-0.6B-Base`, `distilgpt2 + aragpt2-base`) prove insufficient on Arabic/mixed benchmarks and you explicitly request a forked/downgraded test run.
