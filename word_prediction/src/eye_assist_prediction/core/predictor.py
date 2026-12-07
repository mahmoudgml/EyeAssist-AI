"""Unified Hybrid Bilingual AAC Word Prediction Engine (strictly decoupled from FastAPI)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from ..models.aac_lexicon import SUPPRESSED_TOKENS
from ..models.lexical_engine import BilingualLexicalEngine, LexicalCandidate
from ..models.neural_lm import CausalLMBackend
from ..personalization.store import InMemoryPersonalizationStore, PersonalizationStore
from .schemas import (
    HealthStatus,
    LearnEventRequest,
    PersonalizationSnapshot,
    PredictionMode,
    PredictRequest,
    PredictResponse,
    SuggestionItem,
    SuggestionKind,
)
from .text_processing import (
    LanguageDetectorAdapter,
    normalize_lookup_key,
    parse_input_context,
)


def _format_english_casing(word: str, capitalize: bool) -> str:
    if word.lower() == "i":
        return "I"
    if word.lower().startswith("i'"):
        return "I" + word[1:]
    if capitalize and word:
        return word[0].upper() + word[1:]
    return word


def _softmax_normalize_scores(raw_items: list[tuple[str, float, str, SuggestionKind]]) -> list[tuple[str, float, str, SuggestionKind]]:
    if not raw_items:
        return []
    max_s = max(s for _, s, _, _ in raw_items)
    exps = [math.exp(max(-12.0, min(12.0, (s - max_s) * 1.3))) for _, s, _, _ in raw_items]
    denom = sum(exps) or 1.0
    out = []
    for (w, _s, src, kind), e in zip(raw_items, exps, strict=False):
        # Map into intuitive confidence score [0.05 .. 0.99] preserving strict rank order
        prob = e / denom
        calibrated = round(min(0.99, max(0.05, prob)), 4)
        out.append((w, calibrated, src, kind))
    return out


@dataclass
class PredictorConfig:
    """Tuning weights for hybrid fusion of Pretrained LM, AAC Priors, Lexical, and Personalization."""

    lm_weight: float = 1.0
    aac_ngram_weight: float = 2.4
    aac_boost_weight: float = 0.45
    zipf_weight: float = 0.16
    user_history_weight: float = 5.2
    use_lingua: bool = True


class WordPredictor:
    """Main context-aware bilingual AAC prediction engine with automatic lightweight fallback."""

    def __init__(
        self,
        *,
        lexical: BilingualLexicalEngine | None = None,
        neural_lm: CausalLMBackend | None = None,
        personalization: PersonalizationStore | None = None,
        config: PredictorConfig | None = None,
    ) -> None:
        self.config = config or PredictorConfig()
        self.lexical = lexical or BilingualLexicalEngine()
        self.neural_lm = neural_lm
        self.personalization = personalization or InMemoryPersonalizationStore()
        self.detector = LanguageDetectorAdapter(use_lingua=self.config.use_lingua)
        self._started_at = time.monotonic()

    @property
    def model_id(self) -> str:
        if self.neural_lm is not None:
            return f"hybrid({self.neural_lm.model_id}+{self.lexical.provider.backend_name})"
        return f"lightweight({self.lexical.provider.backend_name})"

    def health(self) -> HealthStatus:
        return HealthStatus(
            status="ok",
            ready=True,
            model_id=self.model_id,
            neural_loaded=(self.neural_lm is not None),
            lexical_backend=self.lexical.provider.backend_name,
            supported_languages=["ar", "en", "mixed"],
            uptime_seconds=round(time.monotonic() - self._started_at, 2),
        )

    def learn(self, req: LearnEventRequest) -> int:
        return self.personalization.learn_text(
            req.user_id,
            req.text,
            weight=2 if req.selected_suggestion else 1,
        )

    def export_user_profile(self, user_id: str) -> PersonalizationSnapshot:
        return self.personalization.export_snapshot(user_id)

    def import_user_profile(self, snapshot: PersonalizationSnapshot) -> None:
        self.personalization.import_snapshot(snapshot)

    def clear_user_profile(self, user_id: str) -> bool:
        return self.personalization.clear_user(user_id)

    def predict(self, req: PredictRequest) -> PredictResponse:
        t0 = time.perf_counter()
        parsed = parse_input_context(
            req.text,
            cursor_position=req.cursor_position,
            language_hint=req.language_hint,
            detector=self.detector,
        )
        lang = parsed.target_language
        k = req.max_suggestions

        user_scores: dict[str, float] = {}
        if req.user_id:
            user_scores = self.personalization.score_candidates(
                req.user_id,
                parsed.context_tokens,
                parsed.active_prefix,
                lang,
            )

        fallback_used = False

        if parsed.mode == PredictionMode.EMPTY:
            ranked = self._rank_empty_starters(lang, user_scores, k, parsed.capitalize_english)
            replace_len = 0
        elif parsed.mode == PredictionMode.PREFIX_COMPLETION:
            ranked, fallback_used = self._rank_prefix_completions(
                parsed.context_text,
                parsed.context_tokens,
                parsed.active_prefix,
                lang,
                user_scores,
                k,
                parsed.capitalize_english,
            )
            replace_len = len(parsed.active_prefix)
        else:
            ranked, fallback_used = self._rank_next_words(
                parsed.context_text,
                parsed.context_tokens,
                lang,
                user_scores,
                k,
                parsed.capitalize_english,
            )
            replace_len = 0

        calibrated = _softmax_normalize_scores(ranked[:k])
        suggestions = [
            SuggestionItem(
                text=word,
                insert_text=f"{word} ",
                replace_length=replace_len,
                kind=kind,
                language="ar" if lang == "ar" else "en",
                score=score,
                source=src,
            )
            for word, score, src, kind in calibrated
        ]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PredictResponse(
            suggestions=suggestions,
            detected_language=parsed.detected_language,
            target_language="ar" if lang == "ar" else "en",
            prediction_mode=parsed.mode,
            active_prefix=parsed.active_prefix,
            latency_ms=latency_ms,
            model_id=self.model_id,
            fallback_used=fallback_used,
        )

    def _rank_empty_starters(
        self,
        lang: str,
        user_scores: dict[str, float],
        k: int,
        capitalize_en: bool,
    ) -> list[tuple[str, float, str, SuggestionKind]]:
        starters = self.lexical.get_starters(lang, limit=max(k + 4, 8))
        combined: dict[str, tuple[str, float, str, SuggestionKind]] = {}

        for cand in starters:
            disp = _format_english_casing(cand.word, capitalize_en) if lang == "en" else cand.word
            nkey = normalize_lookup_key(disp, lang)
            u_sc = user_scores.get(cand.word, user_scores.get(disp, 0.0))
            score = 0.25 * cand.zipf_score + 0.5 * cand.aac_boost + self.config.user_history_weight * u_sc
            kind = SuggestionKind.PERSONALIZED if u_sc > 0.25 else SuggestionKind.STARTER
            src = "user_history" if u_sc > 0.25 else cand.source
            combined[nkey] = (disp, score, src, kind)

        for u_word, u_sc in user_scores.items():
            disp = _format_english_casing(u_word, capitalize_en) if lang == "en" else u_word
            nkey = normalize_lookup_key(disp, lang)
            if nkey not in combined:
                combined[nkey] = (
                    disp,
                    1.2 + self.config.user_history_weight * u_sc,
                    "user_history",
                    SuggestionKind.PERSONALIZED,
                )

        ordered = sorted(combined.values(), key=lambda item: item[1], reverse=True)
        return ordered[:k]

    def _rank_prefix_completions(
        self,
        context_text: str,
        context_tokens: list[str],
        prefix: str,
        lang: str,
        user_scores: dict[str, float],
        k: int,
        capitalize_en: bool,
    ) -> list[tuple[str, float, str, SuggestionKind]] | tuple[list[tuple[str, float, str, SuggestionKind]], bool]:
        lex_cands = self.lexical.match_prefix(prefix, lang, context_tokens, limit=24)
        cand_map: dict[str, LexicalCandidate] = {
            normalize_lookup_key(c.word, lang): c for c in lex_cands
        }

        # Add personal words matching this prefix even if absent from general lexicon (e.g., family names!)
        for u_word in user_scores:
            nkey = normalize_lookup_key(u_word, lang)
            if nkey not in cand_map:
                cand_map[nkey] = LexicalCandidate(
                    word=u_word,
                    language=lang,
                    zipf_score=5.2,
                    aac_boost=0.5,
                    ngram_prob=0.0,
                    is_exact_prefix=True,
                    source="user_history",
                )

        lm_scores: dict[str, float] = {}
        fallback_used = False

        if self.neural_lm is not None and context_text.strip():
            try:
                # Also pull direct single-token LM vocab words matching prefix (captures rich open-domain words!)
                if hasattr(self.neural_lm, "match_single_token_prefix"):
                    direct_lm = self.neural_lm.match_single_token_prefix(
                        context_text, prefix, lang, top_k=12
                    )
                    for dm_word, dm_lp in direct_lm.items():
                        # Only admit real dictionary words from raw BPE vocab during prefix completion
                        if not self.lexical.is_known_word(dm_word, lang):
                            continue
                        nkey = normalize_lookup_key(dm_word, lang)
                        lm_scores[nkey] = dm_lp
                        if nkey not in cand_map:
                            cand_map[nkey] = LexicalCandidate(
                                word=dm_word,
                                language=lang,
                                zipf_score=self.lexical.zipf_score(dm_word, lang) or 4.2,
                                aac_boost=self.lexical.aac_boost_score(dm_word, lang),
                                ngram_prob=0.0,
                                is_exact_prefix=True,
                                source="hybrid_lm",
                            )

                # During prefix completion, ONLY single-pass score top 8 multi-token lexical candidates when
                # prefix is short (<= 3 chars); for >= 4 char prefixes, lexical+AAC+single-token LM is already exact & saves ~80ms!
                to_score = (
                    [
                        c.word
                        for nkey, c in list(cand_map.items())[:8]
                        if nkey not in lm_scores
                    ]
                    if len(prefix) <= 3
                    else []
                )
                if to_score:
                    scored = self.neural_lm.score_candidates(context_text, to_score, lang)
                    for w, lp in scored.items():
                        lm_scores[normalize_lookup_key(w, lang)] = lp
            except Exception:
                fallback_used = True

        # Rescale LM log-probs relative to best candidate in pool so scale is stable across models
        best_lm = max(lm_scores.values()) if lm_scores else -8.0

        scored_items: list[tuple[str, float, str, SuggestionKind]] = []
        for nkey, cand in cand_map.items():
            if cand.word.lower() in SUPPRESSED_TOKENS:
                continue
            disp = _format_english_casing(cand.word, capitalize_en) if lang == "en" else cand.word
            u_sc = max(user_scores.get(cand.word, 0.0), user_scores.get(disp, 0.0))

            rel_lm = 0.0
            has_lm = nkey in lm_scores
            if has_lm:
                # Relative log-prob in [-6.0 .. 0.0] mapped smoothly to [0.0 .. 3.0]
                rel_lm = max(-6.0, lm_scores[nkey] - best_lm) * 0.55 + 3.0

            exact_bonus = 2.0 if cand.is_exact_prefix else 0.0
            total = (
                exact_bonus
                + self.config.lm_weight * rel_lm
                + self.config.aac_ngram_weight * cand.ngram_prob
                + self.config.aac_boost_weight * cand.aac_boost
                + self.config.zipf_weight * cand.zipf_score
                + self.config.user_history_weight * u_sc
            )
            if u_sc >= 0.25:
                src = "user_history"
                kind = SuggestionKind.PERSONALIZED
            elif has_lm and rel_lm >= 1.8:
                src = "hybrid_lm"
                kind = SuggestionKind.COMPLETION
            else:
                src = cand.source
                kind = SuggestionKind.COMPLETION

            scored_items.append((disp, total, src, kind))

        scored_items.sort(key=lambda item: item[1], reverse=True)
        return scored_items[:k], fallback_used

    def _rank_next_words(
        self,
        context_text: str,
        context_tokens: list[str],
        lang: str,
        user_scores: dict[str, float],
        k: int,
        capitalize_en: bool,
    ) -> tuple[list[tuple[str, float, str, SuggestionKind]], bool]:
        lex_cands = self.lexical.top_next_word_candidates(context_tokens, lang, limit=24)
        pool: dict[str, tuple[str, float, float, float, str]] = {}
        # value: (surface, zipf, aac_boost, ngram_prob, base_source)
        for c in lex_cands:
            nkey = normalize_lookup_key(c.word, lang)
            pool[nkey] = (c.word, c.zipf_score, c.aac_boost, c.ngram_prob, c.source)

        for u_word in user_scores:
            nkey = normalize_lookup_key(u_word, lang)
            if nkey not in pool:
                pool[nkey] = (
                    u_word,
                    self.lexical.zipf_score(u_word, lang) or 5.0,
                    self.lexical.aac_boost_score(u_word, lang),
                    0.0,
                    "user_history",
                )

        lm_scores: dict[str, float] = {}
        fallback_used = False

        if self.neural_lm is not None and context_text.strip():
            try:
                lm_next = self.neural_lm.predict_next_words(context_text, lang, top_k=18)
                for w, lp in lm_next.items():
                    if w.lower() in SUPPRESSED_TOKENS:
                        continue
                    if len(w) <= 2 and not self.lexical.is_known_word(w, lang):
                        continue
                    nkey = normalize_lookup_key(w, lang)
                    if lp > lm_scores.get(nkey, -1e9):
                        lm_scores[nkey] = lp
                    if nkey not in pool:
                        pool[nkey] = (
                            w,
                            self.lexical.zipf_score(w, lang) or 4.3,
                            self.lexical.aac_boost_score(w, lang),
                            0.0,
                            "hybrid_lm",
                        )

                # Also score top AAC N-gram & personalized candidates with the LM so they compete on the same scale!
                unscored_priority = [
                    surf
                    for nkey, (surf, _z, aac_b, ng_p, _src) in list(pool.items())[:14]
                    if nkey not in lm_scores and (ng_p > 0.0 or aac_b > 0.5 or surf in user_scores)
                ]
                if unscored_priority:
                    extra = self.neural_lm.score_candidates(context_text, unscored_priority, lang)
                    for w, lp in extra.items():
                        nkey = normalize_lookup_key(w, lang)
                        if lp > lm_scores.get(nkey, -1e9):
                            lm_scores[nkey] = lp
            except Exception:
                fallback_used = True

        best_lm = max(lm_scores.values()) if lm_scores else -8.0
        last_word_norm = normalize_lookup_key(context_tokens[-1], lang) if context_tokens else ""

        scored_items: list[tuple[str, float, str, SuggestionKind]] = []
        for nkey, (surf, zipf, aac_b, ng_p, base_src) in pool.items():
            # Prevent awkward immediate repetition ("water water")
            if nkey and nkey == last_word_norm:
                continue
            disp = _format_english_casing(surf, capitalize_en) if lang == "en" else surf
            u_sc = max(user_scores.get(surf, 0.0), user_scores.get(disp, 0.0))

            rel_lm = 0.0
            has_lm = nkey in lm_scores
            if has_lm:
                rel_lm = max(-6.5, lm_scores[nkey] - best_lm) * 0.62 + 3.4

            total = (
                self.config.lm_weight * rel_lm
                + self.config.aac_ngram_weight * ng_p
                + self.config.aac_boost_weight * aac_b
                + self.config.zipf_weight * zipf
                + self.config.user_history_weight * u_sc
            )
            if u_sc >= 0.25:
                src = "user_history"
                kind = SuggestionKind.PERSONALIZED
            elif has_lm and rel_lm >= 1.9:
                src = "hybrid_lm"
                kind = SuggestionKind.NEXT_WORD
            else:
                src = base_src
                kind = SuggestionKind.NEXT_WORD

            scored_items.append((disp, total, src, kind))

        scored_items.sort(key=lambda item: item[1], reverse=True)
        return scored_items[:k], fallback_used
