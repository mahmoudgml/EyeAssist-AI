"""Bilingual (Arabic & English) script analysis, dialect-tolerant normalization, and context parsing."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .schemas import LanguageCode, PredictionMode

# Arabic Unicode ranges (Standard + Supplement + Extended)
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")

# Arabic diacritics (Tashkeel / Harakat) and Tatweel (Kashida)
_ARABIC_DIACRITICS_RE = re.compile(r"[\u0617-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")

# Word tokenizer preserving English contractions (don't, I'm) and Arabic clitic words
_TOKEN_RE = re.compile(r"[\u0600-\u06FF]+|[A-Za-z]+(?:'[A-Za-z]+)?|\d+")

# Sentence-ending punctuation across English & Arabic
_SENTENCE_END_RE = re.compile(r"[.!?؟]\s*$")


@dataclass(frozen=True)
class ParsedContext:
    """Structured decomposition of the active text buffer at the cursor."""

    text_before_cursor: str
    context_text: str
    context_tokens: list[str]
    active_prefix: str
    mode: PredictionMode
    detected_language: LanguageCode
    target_language: str  # "ar" or "en"
    capitalize_english: bool


def strip_arabic_diacritics(text: str) -> str:
    """Remove optional Arabic Harakat/Tashkeel and Tatweel while keeping base letters intact."""
    return _ARABIC_DIACRITICS_RE.sub("", unicodedata.normalize("NFKC", text))


def normalize_arabic_soft(word: str) -> str:
    """Dialect- & orthography-tolerant Arabic key for prefix matching (never alters display text).

    Allows natural matching across common everyday spelling variations without forcing MSA:
      - Alef variants (أ / إ / آ / ٱ) -> ا
      - Alef Maqsura (ى) -> ي
      - Ta Marbuta (ة) -> ه (so 'ميه' and 'مية' cross-match smoothly)
      - Strips optional Harakat & Tatweel.
    """
    cleaned = strip_arabic_diacritics(word.strip())
    table = str.maketrans(
        {
            "أ": "ا",
            "إ": "ا",
            "آ": "ا",
            "ٱ": "ا",
            "ى": "ي",
            "ة": "ه",
            "ؤ": "و",
            "ئ": "ي",
        }
    )
    return cleaned.translate(table)


def normalize_lookup_key(word: str, lang: str | None = None) -> str:
    """Return canonical matching key for either Arabic or English words."""
    w = word.strip()
    if not w:
        return ""
    if lang == "ar" or contains_arabic(w):
        return normalize_arabic_soft(w)
    return w.lower()


def contains_arabic(text: str) -> bool:
    return bool(_ARABIC_CHAR_RE.search(text))


def contains_latin(text: str) -> bool:
    return bool(_LATIN_CHAR_RE.search(text))


def detect_word_script(word: str) -> str | None:
    """Return 'ar', 'en', or None for a single token/prefix."""
    has_ar = contains_arabic(word)
    has_en = contains_latin(word)
    if has_ar and not has_en:
        return "ar"
    if has_en and not has_ar:
        return "en"
    if has_ar:
        return "ar"
    return None


def tokenize_words(text: str) -> list[str]:
    """Extract ordered Arabic/English/numeric word tokens."""
    return _TOKEN_RE.findall(strip_arabic_diacritics(text))


class LanguageDetectorAdapter:
    """Fast script-first detector with optional Lingua (`lingua-language-detector`) refinement."""

    def __init__(self, use_lingua: bool = True) -> None:
        self._lingua = None
        if use_lingua:
            try:
                from lingua import Language, LanguageDetectorBuilder

                self._lingua = (
                    LanguageDetectorBuilder.from_languages(Language.ARABIC, Language.ENGLISH)
                    .with_preloaded_language_models()
                    .build()
                )
            except Exception:
                self._lingua = None

    def analyze(
        self,
        context_tokens: list[str],
        active_prefix: str,
        language_hint: LanguageCode = LanguageCode.AUTO,
    ) -> tuple[LanguageCode, str]:
        """Return (detected_overall_language, target_suggestion_language ['ar'|'en'])."""
        ar_tokens = sum(1 for t in context_tokens if contains_arabic(t))
        en_tokens = sum(1 for t in context_tokens if contains_latin(t))
        prefix_script = detect_word_script(active_prefix)

        if prefix_script == "ar":
            ar_tokens += 1
        elif prefix_script == "en":
            en_tokens += 1

        if ar_tokens > 0 and en_tokens > 0:
            detected = LanguageCode.MIXED
        elif ar_tokens > 0:
            detected = LanguageCode.ARABIC
        elif en_tokens > 0:
            detected = LanguageCode.ENGLISH
        else:
            detected = (
                language_hint
                if language_hint in (LanguageCode.ARABIC, LanguageCode.ENGLISH)
                else LanguageCode.ENGLISH
            )

        # Target suggestion language priority:
        # 1) Active prefix script ALWAYS wins (e.g. typing 'hos' inside an Arabic sentence completes 'hospital').
        if prefix_script in ("ar", "en"):
            return detected, prefix_script

        # 2) Explicit keyboard layout hint from Flutter UI ('ar' or 'en') wins at word boundaries!
        if language_hint == LanguageCode.ARABIC:
            return detected, "ar"
        if language_hint == LanguageCode.ENGLISH:
            return detected, "en"

        # 3) Otherwise follow the most recent word's script (natural continuation in code-switching),
        #    with special awareness of Arabic definite article 'ال' before an English/Arabic noun.
        for tok in reversed(context_tokens):
            sc = detect_word_script(tok)
            if sc in ("ar", "en"):
                return detected, sc

        # 4) Fallback to Lingua if installed, else English default.
        if self._lingua is not None and context_tokens:
            joined = " ".join(context_tokens[-5:])
            res = self._lingua.detect_language_of(joined)
            if res is not None and getattr(res, "name", "") == "ARABIC":
                return detected, "ar"

        return detected, "en"


def parse_input_context(
    text: str,
    cursor_position: int | None = None,
    language_hint: LanguageCode = LanguageCode.AUTO,
    detector: LanguageDetectorAdapter | None = None,
) -> ParsedContext:
    """Split raw buffer at cursor into preceding context and active partial word prefix."""
    pos = len(text) if cursor_position is None else max(0, min(len(text), cursor_position))
    before = text[:pos]

    if not before or not before.strip():
        det_lang, target_lang = (detector or LanguageDetectorAdapter(use_lingua=False)).analyze(
            [], "", language_hint
        )
        return ParsedContext(
            text_before_cursor=before,
            context_text="",
            context_tokens=[],
            active_prefix="",
            mode=PredictionMode.EMPTY,
            detected_language=det_lang,
            target_language=target_lang,
            capitalize_english=(target_lang == "en"),
        )

    # Check whether cursor sits immediately at the end of an active word (no trailing whitespace/punctuation)
    tail_match = re.search(r"([\u0600-\u06FF\u064B-\u065F\u0640]+|[A-Za-z]+(?:'[A-Za-z]*)*)$", before)
    if tail_match:
        active_prefix = strip_arabic_diacritics(tail_match.group(1))
        context_text = before[: tail_match.start()].rstrip()
        mode = PredictionMode.PREFIX_COMPLETION
    else:
        active_prefix = ""
        context_text = before.rstrip()
        mode = PredictionMode.NEXT_WORD

    context_tokens = tokenize_words(context_text)
    det = detector or LanguageDetectorAdapter(use_lingua=False)
    detected_lang, target_lang = det.analyze(context_tokens, active_prefix, language_hint)

    cap_en = False
    if target_lang == "en" and (
        not context_text
        or _SENTENCE_END_RE.search(context_text)
        or (active_prefix and active_prefix[0].isupper())
    ):
        cap_en = True

    return ParsedContext(
        text_before_cursor=before,
        context_text=context_text,
        context_tokens=context_tokens,
        active_prefix=active_prefix,
        mode=mode,
        detected_language=detected_lang,
        target_language=target_lang,
        capitalize_english=cap_en,
    )
