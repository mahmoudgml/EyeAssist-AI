"""Modular bilingual lexical, prefix, typo-recovery, and N-gram engine.

Design notes on `wordfreq` (Decision 2 compliance):
  - `wordfreq` Python code is Apache-2.0, while its bundled frequency data is CC BY-SA 4.0.
  - This module defines an abstract `LexiconProvider` so `WordfreqLexiconProvider` is strictly
    optional and replaceable at runtime (`use_wordfreq=False` uses `BuiltInLexiconProvider`
    with zero CC BY-SA data).
  - No `wordfreq` data files are copied or redistributed in this repository.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass

from ..core.text_processing import (
    contains_arabic,
    contains_latin,
    normalize_lookup_key,
    tokenize_words,
)
from .aac_lexicon import (
    AAC_DOMAIN_SENTENCES_AR,
    AAC_DOMAIN_SENTENCES_EN,
    AAC_STARTERS_AR,
    AAC_STARTERS_EN,
    CORE_CONVERSATIONAL_WORDS_AR,
    CORE_CONVERSATIONAL_WORDS_EN,
    SUPPRESSED_TOKENS,
)


class LexiconProvider(ABC):
    """Replaceable source of base unigram log-frequencies (Zipf scale ~ [1.0 .. 7.5])."""

    @property
    @abstractmethod
    def backend_name(self) -> str: ...

    @abstractmethod
    def iter_words(self, lang: str, limit: int = 25000) -> list[tuple[str, float]]: ...


class BuiltInLexiconProvider(LexiconProvider):
    """100% Apache-2.0 / CC-BY-4.0 built-in AAC + everyday conversational lexicon."""

    @property
    def backend_name(self) -> str:
        return "builtin_aac_only"

    def iter_words(self, lang: str, limit: int = 25000) -> list[tuple[str, float]]:
        base = CORE_CONVERSATIONAL_WORDS_AR if lang == "ar" else CORE_CONVERSATIONAL_WORDS_EN
        out: list[tuple[str, float]] = []
        total = max(len(base), 1)
        for idx, word in enumerate(base[:limit]):
            # Smooth Zipf-like score in [4.2 .. 6.6]
            zipf = 6.6 - 2.4 * (idx / total)
            out.append((word, zipf))
        return out


class WordfreqLexiconProvider(LexiconProvider):
    """Optional adapter loading `wordfreq` at runtime via `pip` without redistributing its data."""

    def __init__(self, per_lang_limit: int = 30000) -> None:
        import wordfreq  # Optional runtime import

        self._wf = wordfreq
        self._limit = per_lang_limit
        self._fallback = BuiltInLexiconProvider()

    @property
    def backend_name(self) -> str:
        return "wordfreq_plus_aac"

    def iter_words(self, lang: str, limit: int = 30000) -> list[tuple[str, float]]:
        cap = min(limit, self._limit)
        seen: dict[str, float] = {}

        # Include built-in multi-dialect & AAC words first so colloquial words are guaranteed present
        for word, zipf in self._fallback.iter_words(lang, limit=cap):
            seen[word] = zipf

        for word in self._wf.top_n_list(lang, cap):
            if len(word) < 1 or any(ch.isdigit() for ch in word):
                continue
            if lang == "ar" and not contains_arabic(word):
                continue
            if lang == "en" and not contains_latin(word):
                continue
            if word.lower() in SUPPRESSED_TOKENS:
                continue
            z = float(self._wf.zipf_frequency(word, lang))
            if z > seen.get(word, 0.0):
                seen[word] = z

        return sorted(seen.items(), key=lambda kv: kv[1], reverse=True)[:cap]


def create_lexicon_provider(prefer_wordfreq: bool = True, limit: int = 30000) -> LexiconProvider:
    """Create optional `WordfreqLexiconProvider` if installed and enabled, else `BuiltInLexiconProvider`."""
    if prefer_wordfreq:
        try:
            return WordfreqLexiconProvider(per_lang_limit=limit)
        except Exception:
            return BuiltInLexiconProvider()
    return BuiltInLexiconProvider()


@dataclass(frozen=True)
class LexicalCandidate:
    word: str
    language: str
    zipf_score: float
    aac_boost: float
    ngram_prob: float
    is_exact_prefix: bool
    source: str


def _is_one_edit_away(a: str, b: str) -> bool:
    """Fast bounded Damerau-Levenshtein <= 1 check for short gaze-typo recovery."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if a == b:
        return True
    i = j = diffs = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            # Check adjacent transposition
            if i + 1 < la and j + 1 < lb and a[i] == b[j + 1] and a[i + 1] == b[j]:
                return a[i + 2 :] == b[j + 2 :]
            diffs += 1
            if diffs > 1:
                return False
            if la > lb:
                i += 1
            elif lb > la:
                j += 1
            else:
                i += 1
                j += 1
    return True


class BilingualLexicalEngine:
    """Fast (< 3 ms) prefix completion, 1-edit typo recovery, and AAC N-gram backoff engine."""

    def __init__(self, provider: LexiconProvider | None = None) -> None:
        self.provider = provider or create_lexicon_provider(prefer_wordfreq=True)
        self._unigram_zipf: dict[str, dict[str, float]] = {"ar": {}, "en": {}}
        self._aac_unigram_boost: dict[str, dict[str, float]] = {
            "ar": defaultdict(float),
            "en": defaultdict(float),
        }
        # Normalized-key -> best display surface forms [(surface, zipf), ...]
        self._norm_to_surfaces: dict[str, dict[str, list[tuple[str, float]]]] = {
            "ar": defaultdict(list),
            "en": defaultdict(list),
        }
        # Prefix buckets (1..5 chars of normalized key -> top surfaces) for sub-millisecond retrieval
        self._prefix_index: dict[str, dict[str, list[str]]] = {
            "ar": defaultdict(list),
            "en": defaultdict(list),
        }
        # Interpolated AAC domain N-grams: (w_{i-2}, w_{i-1}) -> {next_surface: count}
        self._trigrams: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._bigrams: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

        self._build_indices()

    def _build_indices(self) -> None:
        # 1. Train AAC N-grams and boosts from curated bilingual AAC communication bank
        for lang, sentences in (
            ("en", AAC_DOMAIN_SENTENCES_EN),
            ("ar", AAC_DOMAIN_SENTENCES_AR),
        ):
            for sent in sentences:
                tokens = tokenize_words(sent)
                norm_tokens = [normalize_lookup_key(t) for t in tokens]
                for surf, nkey in zip(tokens, norm_tokens, strict=False):
                    t_lang = "ar" if contains_arabic(surf) else "en"
                    surface = surf if t_lang == "ar" else (surf if surf == "I" else surf.lower())
                    self._aac_unigram_boost[t_lang][nkey] += 1.0
                    if surface not in self._unigram_zipf[t_lang]:
                        self._unigram_zipf[t_lang][surface] = 5.6
                for idx in range(len(tokens) - 1):
                    nxt = tokens[idx + 1]
                    nxt_lang = "ar" if contains_arabic(nxt) else "en"
                    nxt_surf = nxt if nxt_lang == "ar" else (nxt if nxt == "I" else nxt.lower())
                    w1 = norm_tokens[idx]
                    self._bigrams[w1][nxt_surf] += 1
                    if idx >= 1:
                        w0 = norm_tokens[idx - 1]
                        self._trigrams[(w0, w1)][nxt_surf] += 1

        # 2. Load general lexicon from modular provider
        for lang in ("en", "ar"):
            for word, zipf in self.provider.iter_words(lang, limit=30000):
                surf = word if lang == "ar" else ("I" if word == "i" else word.lower())
                if surf.lower() in SUPPRESSED_TOKENS:
                    continue
                if zipf > self._unigram_zipf[lang].get(surf, 0.0):
                    self._unigram_zipf[lang][surf] = zipf

            # Sort all words by (aac_boost_bonus + zipf) so prefix buckets are pre-ranked
            ranked_surfaces = sorted(
                self._unigram_zipf[lang].items(),
                key=lambda kv: kv[1] + 0.35 * min(4.0, self._aac_unigram_boost[lang].get(normalize_lookup_key(kv[0], lang), 0.0)),
                reverse=True,
            )

            for surf, zipf in ranked_surfaces:
                nkey = normalize_lookup_key(surf, lang)
                if not nkey:
                    continue
                self._norm_to_surfaces[lang][nkey].append((surf, zipf))
                max_plen = min(len(nkey), 6)
                for plen in range(1, max_plen + 1):
                    bucket = self._prefix_index[lang][nkey[:plen]]
                    if len(bucket) < 120 and surf not in bucket:
                        bucket.append(surf)

    def get_starters(self, lang: str, limit: int = 8) -> list[LexicalCandidate]:
        starters = AAC_STARTERS_AR if lang == "ar" else AAC_STARTERS_EN
        return [
            LexicalCandidate(
                word=w,
                language=lang,
                zipf_score=6.5 - 0.1 * i,
                aac_boost=2.0,
                ngram_prob=0.25,
                is_exact_prefix=True,
                source="aac_starter",
            )
            for i, w in enumerate(starters[:limit])
        ]

    def get_ngram_next_words(
        self, context_tokens: list[str], target_lang: str, limit: int = 30
    ) -> dict[str, float]:
        """Return interpolated trigram + bigram AAC continuation probabilities."""
        if not context_tokens:
            return {}
        norm_ctx = [normalize_lookup_key(t) for t in context_tokens]
        scores: dict[str, float] = defaultdict(float)

        w_last = norm_ctx[-1]
        bi = self._bigrams.get(w_last)
        if bi:
            bi_total = sum(bi.values())
            for word, cnt in bi.items():
                w_lang = "ar" if contains_arabic(word) else "en"
                if w_lang == target_lang:
                    scores[word] += 0.35 * (cnt / bi_total)

        if len(norm_ctx) >= 2:
            tri = self._trigrams.get((norm_ctx[-2], norm_ctx[-1]))
            if tri:
                tri_total = sum(tri.values())
                for word, cnt in tri.items():
                    w_lang = "ar" if contains_arabic(word) else "en"
                    if w_lang == target_lang:
                        scores[word] += 0.65 * (cnt / tri_total)

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:limit]
        return dict(ranked)

    def match_prefix(
        self,
        prefix: str,
        lang: str,
        context_tokens: list[str],
        limit: int = 40,
    ) -> list[LexicalCandidate]:
        """Return context-boosted exact prefix matches plus 1-edit gaze-typo fallback if scarce."""
        npref = normalize_lookup_key(prefix, lang)
        if not npref:
            return []

        ngram_probs = self.get_ngram_next_words(context_tokens, lang, limit=60)
        lookup_key = npref[:6]
        raw_pool = list(self._prefix_index[lang].get(lookup_key, ()))

        # Also check N-gram context predictions that match this prefix even if outside top-120 bucket
        for ng_word in ngram_probs:
            if normalize_lookup_key(ng_word, lang).startswith(npref) and ng_word not in raw_pool:
                raw_pool.append(ng_word)

        # If prefix > 6 chars, filter full key startswith (strictly longer completions first)
        exact_matches: list[str] = []
        same_len_matches: list[str] = []
        for surf in raw_pool:
            nkey = normalize_lookup_key(surf, lang)
            if nkey.startswith(npref) and len(nkey) > len(npref):
                exact_matches.append(surf)
            elif nkey == npref and len(npref) >= 3:
                same_len_matches.append(surf)
        if len(exact_matches) < 4:
            exact_matches.extend(same_len_matches)

        # Arabic clitic prefix awareness (e.g., typing 'بأ' or 'لل' or 'وال' where stem is in lexicon)
        if lang == "ar" and len(exact_matches) < 8 and len(npref) >= 3:
            for clitic in ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ب", "ف", "ل"):
                if npref.startswith(clitic) and len(npref) - len(clitic) >= 2:
                    stem_pref = npref[len(clitic) :]
                    for stem_surf in self._prefix_index["ar"].get(stem_pref[:6], ())[:20]:
                        if normalize_lookup_key(stem_surf, "ar").startswith(stem_pref):
                            combined = (clitic if clitic != "لل" else "لل") + (
                                stem_surf[2:] if clitic == "لل" and stem_surf.startswith("ال") else stem_surf
                            )
                            if combined not in exact_matches:
                                exact_matches.append(combined)
                    break

        candidates: list[LexicalCandidate] = []
        seen_norm: set[str] = set()

        for surf in exact_matches:
            nkey = normalize_lookup_key(surf, lang)
            if nkey in seen_norm:
                continue
            seen_norm.add(nkey)
            zipf = self._unigram_zipf[lang].get(surf, 4.5)
            aac_b = min(2.5, math.log1p(self._aac_unigram_boost[lang].get(nkey, 0.0)))
            ng_p = ngram_probs.get(surf, 0.0)
            candidates.append(
                LexicalCandidate(
                    word=surf,
                    language=lang,
                    zipf_score=zipf,
                    aac_boost=aac_b,
                    ngram_prob=ng_p,
                    is_exact_prefix=True,
                    source="aac_ngram" if ng_p > 0 else "lexical_prefix",
                )
            )

        # Gaze-typo 1-edit fallback ONLY when exact prefix matches are fewer than 4 and prefix >= 3 chars
        if len(candidates) < 4 and len(npref) >= 3:
            anchor_bucket = self._prefix_index[lang].get(npref[0], ())
            for surf in anchor_bucket[:200]:
                nkey = normalize_lookup_key(surf, lang)
                if nkey in seen_norm or len(nkey) < len(npref):
                    continue
                if _is_one_edit_away(npref, nkey[: len(npref)]):
                    seen_norm.add(nkey)
                    candidates.append(
                        LexicalCandidate(
                            word=surf,
                            language=lang,
                            zipf_score=self._unigram_zipf[lang].get(surf, 4.0) - 1.0,
                            aac_boost=min(2.0, math.log1p(self._aac_unigram_boost[lang].get(nkey, 0.0))),
                            ngram_prob=ngram_probs.get(surf, 0.0),
                            is_exact_prefix=False,
                            source="typo_recovery",
                        )
                    )
                    if len(candidates) >= limit:
                        break

        candidates.sort(
            key=lambda c: (
                1.0 if c.is_exact_prefix else 0.0,
                4.5 * c.ngram_prob + 0.55 * c.aac_boost + 0.22 * c.zipf_score,
            ),
            reverse=True,
        )
        return candidates[:limit]

    def top_next_word_candidates(
        self, context_tokens: list[str], lang: str, limit: int = 30
    ) -> list[LexicalCandidate]:
        """Return AAC N-gram + high-utility AAC fallback candidates when `active_prefix == ''`."""
        if not context_tokens:
            return self.get_starters(lang, limit=limit)

        ngram_probs = self.get_ngram_next_words(context_tokens, lang, limit=limit)
        out: list[LexicalCandidate] = []
        seen: set[str] = set()

        for surf, prob in ngram_probs.items():
            nkey = normalize_lookup_key(surf, lang)
            seen.add(nkey)
            out.append(
                LexicalCandidate(
                    word=surf,
                    language=lang,
                    zipf_score=self._unigram_zipf[lang].get(surf, 5.0),
                    aac_boost=min(2.5, math.log1p(self._aac_unigram_boost[lang].get(nkey, 0.0)) + 0.5),
                    ngram_prob=prob,
                    is_exact_prefix=True,
                    source="aac_ngram",
                )
            )

        # Pad with top AAC everyday words so lightweight fallback always returns K=4 useful options
        fallback_words = CORE_CONVERSATIONAL_WORDS_AR if lang == "ar" else CORE_CONVERSATIONAL_WORDS_EN
        for surf in fallback_words:
            if len(out) >= limit:
                break
            nkey = normalize_lookup_key(surf, lang)
            if nkey in seen:
                continue
            seen.add(nkey)
            out.append(
                LexicalCandidate(
                    word=surf,
                    language=lang,
                    zipf_score=self._unigram_zipf[lang].get(surf, 5.0),
                    aac_boost=min(2.0, math.log1p(self._aac_unigram_boost[lang].get(nkey, 0.0))),
                    ngram_prob=0.0,
                    is_exact_prefix=True,
                    source="aac_prior",
                )
            )
        return out[:limit]

    def is_known_word(self, word: str, lang: str) -> bool:
        nkey = normalize_lookup_key(word, lang)
        return bool(nkey and nkey in self._norm_to_surfaces[lang])

    def zipf_score(self, word: str, lang: str) -> float:
        if word in self._unigram_zipf[lang]:
            return self._unigram_zipf[lang][word]
        nkey = normalize_lookup_key(word, lang)
        surfaces = self._norm_to_surfaces[lang].get(nkey)
        return surfaces[0][1] if surfaces else 0.0

    def aac_boost_score(self, word: str, lang: str) -> float:
        nkey = normalize_lookup_key(word, lang)
        return min(2.5, math.log1p(self._aac_unigram_boost[lang].get(nkey, 0.0)))
