"""Tests for core prediction behavior, buffer insertion math, modular lexicons, and neural failure fallback."""

from __future__ import annotations

import pytest

from eye_assist_prediction.core.predictor import WordPredictor
from eye_assist_prediction.core.schemas import LanguageCode, PredictRequest
from eye_assist_prediction.models.lexical_engine import (
    BilingualLexicalEngine,
    BuiltInLexiconProvider,
)
from eye_assist_prediction.models.neural_lm import CausalLMBackend, HuggingFaceCausalLM, ModelSpec


class _FailingNeuralBackend(CausalLMBackend):
    """Simulates a runtime neural failure to verify graceful automatic fallback."""

    @property
    def model_id(self) -> str:
        return "mock_failing_lm"

    def predict_next_words(self, context_text: str, target_lang: str, top_k: int = 16) -> dict[str, float]:
        raise RuntimeError("Simulated neural OOM / timeout")

    def score_candidates(self, context_text: str, candidates: list[str], target_lang: str) -> dict[str, float]:
        raise RuntimeError("Simulated neural OOM / timeout")

    def close(self) -> None:
        pass


def test_default_four_suggestions_and_exact_buffer_insertion_math() -> None:
    lex = BilingualLexicalEngine(provider=BuiltInLexiconProvider())
    pred = WordPredictor(lexical=lex, neural_lm=None)

    text = "Please turn off the li"
    resp = pred.predict(PredictRequest(text=text))
    assert len(resp.suggestions) == 4
    top = resp.suggestions[0]
    assert top.text in ("light", "lights")
    assert top.replace_length == 2

    # Simulate Flutter / .NET client applying `replace_length` and `insert_text`
    updated = text[: len(text) - top.replace_length] + top.insert_text
    assert updated in ("Please turn off the light ", "Please turn off the lights ")


def test_arabic_multi_dialect_and_msa_support_without_wordfreq() -> None:
    """Verify modular BuiltInLexiconProvider works 100% independently of `wordfreq`."""
    lex = BilingualLexicalEngine(provider=BuiltInLexiconProvider())
    pred = WordPredictor(lexical=lex, neural_lm=None)
    assert pred.health().lexical_backend == "builtin_aac_only"

    # Egyptian colloquial
    r_eg = pred.predict(PredictRequest(text="أنا عطشان عايز أشرب "))
    words_eg = [s.text for s in r_eg.suggestions]
    assert any(w in words_eg for w in ("مية", "مياه", "ماء"))

    # Levantine colloquial ('بدي') & Gulf ('أبي') recognized cleanly in Arabic
    r_lev = pred.predict(PredictRequest(text="بدي أشرب "))
    assert r_lev.target_language == "ar"
    assert len(r_lev.suggestions) == 4

    # Soft Hamza-free prefix ('ارت') still matches 'أرتاح'
    r_soft = pred.predict(PredictRequest(text="أنا تعبان ومحتاج ار"))
    assert "أرتاح" in [s.text for s in r_soft.suggestions]


def test_empty_buffer_returns_aac_starters_for_selected_language() -> None:
    pred = WordPredictor(
        lexical=BilingualLexicalEngine(provider=BuiltInLexiconProvider()),
        neural_lm=None,
    )
    en_empty = pred.predict(PredictRequest(text="", language_hint=LanguageCode.ENGLISH))
    ar_empty = pred.predict(PredictRequest(text="", language_hint=LanguageCode.ARABIC))

    assert len(en_empty.suggestions) == 4
    assert en_empty.suggestions[0].text == "I"
    assert len(ar_empty.suggestions) == 4
    assert ar_empty.suggestions[0].text == "أنا"


def test_neural_failure_automatically_falls_back_to_lexical_aac() -> None:
    pred = WordPredictor(
        lexical=BilingualLexicalEngine(provider=BuiltInLexiconProvider()),
        neural_lm=_FailingNeuralBackend(),
    )
    r1 = pred.predict(PredictRequest(text="I need my med"))
    assert r1.fallback_used is True
    assert "medicine" in [s.text for s in r1.suggestions]

    r2 = pred.predict(PredictRequest(text="لو سمحت أنا محتاج "))
    assert r2.fallback_used is True
    assert len(r2.suggestions) == 4


def test_security_guard_rejects_unpinned_trust_remote_code() -> None:
    bad_spec = ModelSpec(
        repo_id="example/unreviewed-model",
        revision="main",
        trust_remote_code=True,
    )
    with pytest.raises(ValueError, match="pinned commit SHA"):
        HuggingFaceCausalLM(bad_spec, local_files_only=True)
