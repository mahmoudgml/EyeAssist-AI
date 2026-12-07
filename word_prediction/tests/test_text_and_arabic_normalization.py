"""Unit tests for Arabic/English normalization, dialect handling, language detection, and cursor parsing."""

from __future__ import annotations

from eye_assist_prediction.core.schemas import LanguageCode, PredictionMode
from eye_assist_prediction.core.text_processing import (
    LanguageDetectorAdapter,
    normalize_arabic_soft,
    parse_input_context,
    strip_arabic_diacritics,
)


def test_arabic_soft_normalization_unifies_alef_tamarbuta_and_diacritics() -> None:
    # Diacritics (Tashkeel) and Tatweel stripped cleanly
    assert strip_arabic_diacritics("مَرْحَباً بِكُمْ") == "مرحبا بكم"
    assert strip_arabic_diacritics("مـــســـاعـــدة") == "مساعدة"

    # Soft orthographic equivalences for dialect-friendly matching (Egyptian 'ميه' == 'مية', Alef variants)
    assert normalize_arabic_soft("أحمد") == normalize_arabic_soft("احمد")
    assert normalize_arabic_soft("إبراهيم") == normalize_arabic_soft("ابراهيم")
    assert normalize_arabic_soft("مية") == normalize_arabic_soft("ميه")
    assert normalize_arabic_soft("مستشفى") == normalize_arabic_soft("مستشفي")


def test_parse_input_context_detects_empty_prefix_and_next_word_modes() -> None:
    det = LanguageDetectorAdapter(use_lingua=False)

    empty = parse_input_context("", language_hint=LanguageCode.ARABIC, detector=det)
    assert empty.mode == PredictionMode.EMPTY
    assert empty.target_language == "ar"
    assert empty.active_prefix == ""

    prefix_en = parse_input_context("I want to dr", detector=det)
    assert prefix_en.mode == PredictionMode.PREFIX_COMPLETION
    assert prefix_en.active_prefix == "dr"
    assert prefix_en.context_tokens == ["I", "want", "to"]
    assert prefix_en.target_language == "en"

    next_ar = parse_input_context("لو سمحت أنا محتاج ", detector=det)
    assert next_ar.mode == PredictionMode.NEXT_WORD
    assert next_ar.active_prefix == ""
    assert next_ar.target_language == "ar"
    assert next_ar.detected_language == LanguageCode.ARABIC


def test_code_switching_detection_and_language_hint_override() -> None:
    det = LanguageDetectorAdapter(use_lingua=False)

    # Arabic sentence ending with an English prefix -> detected MIXED, target 'en'
    cs_pref = parse_input_context("أنا رايح ال hos", detector=det)
    assert cs_pref.detected_language == LanguageCode.MIXED
    assert cs_pref.target_language == "en"
    assert cs_pref.active_prefix == "hos"

    # Mixed sentence at space boundary honors explicit keyboard language_hint
    cs_next_en = parse_input_context(
        "عندي meeting مهم مع ال ",
        language_hint=LanguageCode.ENGLISH,
        detector=det,
    )
    assert cs_next_en.detected_language == LanguageCode.MIXED
    assert cs_next_en.target_language == "en"

    # Cursor positioned mid-sentence ignores trailing text after cursor
    mid = parse_input_context("I need wat right now", cursor_position=10, detector=det)
    assert mid.mode == PredictionMode.PREFIX_COMPLETION
    assert mid.active_prefix == "wat"
    assert mid.context_tokens == ["I", "need"]
