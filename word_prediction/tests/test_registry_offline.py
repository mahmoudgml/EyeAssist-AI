"""Tests for model registry profiles, offline cache resolution, and graceful fallback."""

from __future__ import annotations

from pathlib import Path

import pytest

from eye_assist_prediction.core.schemas import PredictRequest
from eye_assist_prediction.models.registry import (
    PINNED_MODEL_SPECS,
    build_predictor,
    default_cache_root,
    find_cached_spec_dir,
)


def test_lightweight_profile_and_empty_cache_graceful_fallback(tmp_path: Path) -> None:
    empty_cache = tmp_path / "empty_hf_cache"
    empty_cache.mkdir()
    db_file = tmp_path / "pers.sqlite3"

    # Explicit lightweight profile
    p_light = build_predictor(profile="lightweight", cache_root=empty_cache, offline=True, db_path=db_file)
    assert p_light.health().neural_loaded is False
    assert p_light.health().model_id.startswith("lightweight(")

    # Auto profile with empty offline cache must gracefully fall back to lexical_only without raising
    p_auto_empty = build_predictor(profile="auto", cache_root=empty_cache, offline=True, db_path=db_file)
    assert p_auto_empty.health().neural_loaded is False
    resp = p_auto_empty.predict(PredictRequest(text="لو سمحت أنا محتاج "))
    assert len(resp.suggestions) == 4


def test_unsupported_profile_raises_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported EYE_ASSIST_PROFILE"):
        build_predictor(profile="unknown_model", cache_root=tmp_path, offline=True)


@pytest.mark.skipif(
    find_cached_spec_dir(default_cache_root(), PINNED_MODEL_SPECS["gpt2"]) is None
    or find_cached_spec_dir(default_cache_root(), PINNED_MODEL_SPECS["aragpt2_base"]) is None,
    reason="Pinned GPT-2 + AraGPT2 weights not cached locally; run scripts/download_models.py first.",
)
def test_auto_profile_loads_cached_dual_gpt2_aragpt2_offline(tmp_path: Path) -> None:
    pred = build_predictor(
        profile="auto",
        offline=True,
        db_path=tmp_path / "offline_neural_test.sqlite3",
    )
    try:
        health = pred.health()
        assert health.neural_loaded is True
        assert "openai-community/gpt2@607a30d7" in health.model_id
        assert "aubmindlab/aragpt2-base@257d7289" in health.model_id

        # English next-word prediction
        r_en = pred.predict(PredictRequest(text="Can you turn off the "))
        assert len(r_en.suggestions) == 4
        assert r_en.fallback_used is False
        assert any(w in [s.text for s in r_en.suggestions] for w in ("light", "lights", "TV", "fan"))

        # Arabic next-word prediction
        r_ar = pred.predict(PredictRequest(text="السلام عليكم ورحمة الله "))
        assert len(r_ar.suggestions) == 4
        assert r_ar.fallback_used is False
        assert "وبركاته" in [s.text for s in r_ar.suggestions]

        # Mixed Arabic-English code-switching prefix completion
        r_mix = pred.predict(PredictRequest(text="عندي ميعاد مع ال doc"))
        assert len(r_mix.suggestions) == 4
        assert "doctor" in [s.text for s in r_mix.suggestions]
    finally:
        if pred.neural_lm is not None:
            pred.neural_lm.close()
