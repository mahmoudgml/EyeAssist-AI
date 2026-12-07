"""Pinned model registry and factory for `WordPredictor` with graceful offline fallback.

Note on `inceptionai/jais-family-590m`:
  Excluded after static security & compatibility audit (`docs/word_prediction/JAIS_REMOTE_CODE_AUDIT.md`)
  due to hard `ImportError` / `ModuleNotFoundError` incompatibilities with `transformers 5.x`,
  `trust_remote_code=True` maintenance risk, and `2.94 GB` FP32 checkpoint size.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from ..core.predictor import PredictorConfig, WordPredictor
from ..personalization.store import (
    InMemoryPersonalizationStore,
    PersonalizationStore,
    SQLitePersonalizationStore,
)
from .lexical_engine import BilingualLexicalEngine, create_lexicon_provider
from .neural_lm import CausalLMBackend, DualMonolingualCausalLM, HuggingFaceCausalLM, ModelSpec

# Verified pinned commit SHAs (all ungated, trust_remote_code=False, safetensors)
PINNED_MODEL_SPECS: dict[str, ModelSpec] = {
    "gpt2": ModelSpec(
        repo_id="openai-community/gpt2",
        revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
        license_id="MIT",
        trust_remote_code=False,
    ),
    "distilgpt2": ModelSpec(
        repo_id="distilbert/distilgpt2",
        revision="2290a62682d06624634c1f46a6ad5be0f47f38aa",
        license_id="Apache-2.0",
        trust_remote_code=False,
    ),
    "aragpt2_base": ModelSpec(
        repo_id="aubmindlab/aragpt2-base",
        revision="257d7289dac3605a6cd903ff71d67a52fc5d09aa",
        license_id="Apache-2.0",
        trust_remote_code=False,
    ),
    "qwen2_5_0_5b": ModelSpec(
        repo_id="Qwen/Qwen2.5-0.5B",
        revision="060db6499f32faf8b98477b0a26969ef7d8b9987",
        license_id="Apache-2.0",
        trust_remote_code=False,
    ),
    "qwen3_0_6b_base": ModelSpec(
        repo_id="Qwen/Qwen3-0.6B-Base",
        revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
        license_id="Apache-2.0",
        trust_remote_code=False,
    ),
}

SUPPORTED_PROFILES = (
    "auto",
    "dual_gpt2_aragpt2",
    "dual_distilgpt2_aragpt2",
    "qwen2_5_0_5b",
    "lightweight",
)


def default_cache_root() -> Path:
    env_dir = os.environ.get("EYE_ASSIST_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    # Default to `<word_prediction_root>/.cache/hf_models`
    pkg_root = Path(__file__).resolve().parents[3]
    return pkg_root / ".cache" / "hf_models"


def find_cached_spec_dir(cache_root: Path, spec: ModelSpec) -> Path | None:
    slug = spec.repo_id.replace("/", "__") + f"__{spec.revision[:8]}"
    direct = cache_root / "shared_models" / slug
    if (direct / "model.safetensors").exists():
        return direct
    for match in cache_root.glob(f"*/{slug}"):
        if (match / "model.safetensors").exists():
            return match
    return None


def load_neural_backend_for_profile(
    profile: str,
    *,
    cache_root: Path | None = None,
    offline: bool = True,
    allow_fallback_to_none: bool = True,
) -> CausalLMBackend | None:
    """Load the requested neural backend from pinned local cache (or return None if unavailable)."""
    if profile == "lightweight":
        return None

    croot = cache_root or default_cache_root()

    def _resolve(key: str) -> ModelSpec | None:
        base = PINNED_MODEL_SPECS[key]
        cached = find_cached_spec_dir(croot, base)
        if cached is not None:
            return replace(base, local_dir=str(cached))
        if not offline:
            return base
        return None

    candidate_order = (
        ["dual_gpt2_aragpt2", "dual_distilgpt2_aragpt2", "qwen2_5_0_5b"]
        if profile == "auto"
        else [profile]
    )

    last_exc: Exception | None = None
    for cand in candidate_order:
        try:
            if cand == "dual_gpt2_aragpt2":
                en_sp, ar_sp = _resolve("gpt2"), _resolve("aragpt2_base")
                if en_sp and ar_sp:
                    return DualMonolingualCausalLM(en_sp, ar_sp, cache_dir=croot, local_files_only=offline)
            elif cand == "dual_distilgpt2_aragpt2":
                en_sp, ar_sp = _resolve("distilgpt2"), _resolve("aragpt2_base")
                if en_sp and ar_sp:
                    return DualMonolingualCausalLM(en_sp, ar_sp, cache_dir=croot, local_files_only=offline)
            elif cand == "qwen2_5_0_5b":
                sp = _resolve("qwen2_5_0_5b")
                if sp:
                    return HuggingFaceCausalLM(sp, cache_dir=croot, local_files_only=offline, num_threads=6)
        except Exception as exc:
            last_exc = exc

    if allow_fallback_to_none:
        return None
    if last_exc is not None:
        raise last_exc
    raise FileNotFoundError(
        f"Cached model weights for profile '{profile}' not found in {croot}. "
        "Run `python scripts/download_models.py` first or set EYE_ASSIST_PROFILE=lightweight."
    )


def build_predictor(
    *,
    profile: str | None = None,
    cache_root: str | Path | None = None,
    offline: bool | None = None,
    db_path: str | Path | None = None,
    prefer_wordfreq: bool | None = None,
    config: PredictorConfig | None = None,
) -> WordPredictor:
    """Construct a configured `WordPredictor` from explicit arguments or environment variables."""
    resolved_profile = (profile or os.environ.get("EYE_ASSIST_PROFILE", "auto")).strip().lower()
    if resolved_profile not in SUPPORTED_PROFILES:
        raise ValueError(f"Unsupported EYE_ASSIST_PROFILE '{resolved_profile}'. Expected one of {SUPPORTED_PROFILES}.")

    resolved_offline = (
        offline
        if offline is not None
        else os.environ.get("EYE_ASSIST_OFFLINE", "1").strip() not in ("0", "false", "no")
    )
    resolved_wf = (
        prefer_wordfreq
        if prefer_wordfreq is not None
        else os.environ.get("EYE_ASSIST_PREFER_WORDFREQ", "1").strip() not in ("0", "false", "no")
    )
    croot = Path(cache_root) if cache_root is not None else default_cache_root()

    store: PersonalizationStore
    resolved_db = db_path if db_path is not None else os.environ.get("EYE_ASSIST_DB_PATH")
    if resolved_db:
        store = SQLitePersonalizationStore(resolved_db)
    else:
        default_sqlite = Path(__file__).resolve().parents[3] / "runtime_data" / "personalization.sqlite3"
        store = SQLitePersonalizationStore(default_sqlite) if os.environ.get("EYE_ASSIST_IN_MEMORY_STORE") != "1" else InMemoryPersonalizationStore()

    lex = BilingualLexicalEngine(provider=create_lexicon_provider(prefer_wordfreq=resolved_wf))
    neural = load_neural_backend_for_profile(
        resolved_profile,
        cache_root=croot,
        offline=resolved_offline,
        allow_fallback_to_none=True,
    )
    return WordPredictor(lexical=lex, neural_lm=neural, personalization=store, config=config)
