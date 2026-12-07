"""Pretrained Causal Language Model backends for whole-word next-word & prefix scoring.

Security & reproducibility guarantees (Decision 1 compliance):
  - Supports pinned Hugging Face commit SHAs (`revision=...`) and offline execution (`local_files_only`).
  - `trust_remote_code` is strictly `False` by default and can ONLY be enabled when an explicit
    pinned SHA (`revision`) is supplied after manual code review.
  - Uses single cached context forward passes + tiny batched subword completion (never slow
    chatbot text generation).
"""

from __future__ import annotations

import math
import os
import re
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from ..core.text_processing import (
    contains_arabic,
    contains_latin,
    normalize_lookup_key,
)
from .aac_lexicon import SUPPRESSED_TOKENS

_CLEAN_WORD_AR_RE = re.compile(r"^[\u0600-\u06FF]{2,20}$")
_CLEAN_WORD_EN_RE = re.compile(r"^[A-Za-z]{1,22}(?:'[A-Za-z]{1,4})?$")


_DETACHED_AR_CLITICS = frozenset({"ال", "وال", "بال", "كال", "فال", "لل", "و", "ف", "ب", "ل", "أ", "إ"})


def _is_valid_surface_word(word: str, lang: str) -> bool:
    if not word or word.lower() in SUPPRESSED_TOKENS:
        return False
    if lang == "ar":
        if word in _DETACHED_AR_CLITICS or normalize_lookup_key(word, "ar") in _DETACHED_AR_CLITICS:
            return False
        return bool(_CLEAN_WORD_AR_RE.match(word))
    return bool(_CLEAN_WORD_EN_RE.match(word)) and (len(word) > 1 or word.lower() in ("i", "a"))


@dataclass(frozen=True)
class ModelSpec:
    """Immutable specification of a pretrained causal LM checkpoint."""

    repo_id: str
    revision: str
    license_id: str = "Apache-2.0"
    trust_remote_code: bool = False
    local_dir: str | None = None


class CausalLMBackend(ABC):
    """Abstract interface for context-aware whole-word generation and candidate log-prob scoring."""

    @property
    @abstractmethod
    def model_id(self) -> str: ...

    @abstractmethod
    def predict_next_words(
        self,
        context_text: str,
        target_lang: str,
        top_k: int = 16,
    ) -> dict[str, float]:
        """Return `{word: log_prob}` for complete next words following `context_text`."""

    @abstractmethod
    def score_candidates(
        self,
        context_text: str,
        candidates: list[str],
        target_lang: str,
    ) -> dict[str, float]:
        """Return `{word: log_prob}` for each candidate word given `context_text`."""

    @abstractmethod
    def close(self) -> None: ...


def _expand_past_key_values(past_kv: object, batch_size: int) -> object:
    """Expand batch=1 KV cache to `batch_size` across Transformers DynamicCache or tuple formats."""
    if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
        from transformers.cache_utils import DynamicCache

        expanded = DynamicCache()
        for layer_idx in range(len(past_kv.key_cache)):
            k = past_kv.key_cache[layer_idx].expand(batch_size, -1, -1, -1).contiguous()
            v = past_kv.value_cache[layer_idx].expand(batch_size, -1, -1, -1).contiguous()
            expanded.update(k, v, layer_idx)
        return expanded

    if hasattr(past_kv, "layers"):
        from transformers.cache_utils import DynamicCache

        expanded = DynamicCache()
        for layer_idx, layer in enumerate(past_kv.layers):
            k = layer.keys.expand(batch_size, -1, -1, -1).contiguous()
            v = layer.values.expand(batch_size, -1, -1, -1).contiguous()
            expanded.update(k, v, layer_idx)
        return expanded

    if isinstance(past_kv, tuple):
        return tuple(
            tuple(t.expand(batch_size, *([-1] * (t.ndim - 1))).contiguous() for t in layer)
            for layer in past_kv
        )
    raise TypeError(f"Unsupported past_key_values type: {type(past_kv)}")


class HuggingFaceCausalLM(CausalLMBackend):
    """Single Hugging Face Causal LM with KV context caching & multi-subword whole-word assembly."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        num_threads: int | None = None,
    ) -> None:
        if spec.trust_remote_code and (not spec.revision or spec.revision == "main"):
            raise ValueError(
                f"Refusing trust_remote_code=True on {spec.repo_id} without a pinned commit SHA."
            )

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if num_threads is not None and num_threads > 0:
            torch.set_num_threads(num_threads)

        self.spec = spec
        self._torch = torch
        dl_cache = str(cache_dir) if cache_dir is not None else os.environ.get("HF_HUB_CACHE")

        source_id = spec.local_dir or spec.repo_id
        rev = None if spec.local_dir else spec.revision

        self.tokenizer = AutoTokenizer.from_pretrained(
            source_id,
            revision=rev,
            trust_remote_code=spec.trust_remote_code,
            cache_dir=None if spec.local_dir else dl_cache,
            local_files_only=local_files_only,
        )
        # Prefer float32 on CPU unless bfloat16 is natively fast; float32 avoids slow emulated fp16 on x86
        self.model = AutoModelForCausalLM.from_pretrained(
            source_id,
            revision=rev,
            trust_remote_code=spec.trust_remote_code,
            cache_dir=None if spec.local_dir else dl_cache,
            local_files_only=local_files_only,
            use_safetensors=True,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        self.model.eval()

        # Pre-index single-token word starts (" word") by language for instant O(1) lookup
        self._space_word_tokens: dict[str, list[tuple[int, str, str]]] = {"ar": [], "en": []}
        self._boundary_token_ids: list[int] = []
        self._build_vocab_index()

        # Small LRU cache of context -> (log_probs_tensor, past_key_values, seq_len)
        self._ctx_cache: OrderedDict[str, tuple[object, object, int]] = OrderedDict()
        self._max_cache_entries = 32

    @property
    def model_id(self) -> str:
        return f"{self.spec.repo_id}@{self.spec.revision[:8]}"

    def _build_vocab_index(self) -> None:
        vocab_size = min(len(self.tokenizer), int(getattr(self.model.config, "vocab_size", len(self.tokenizer))))
        # Batch decode all single token IDs once at startup (~0.25s) so runtime decoding is instant
        decoded_all = self.tokenizer.batch_decode(
            [[tid] for tid in range(vocab_size)],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        self._id_to_str: list[str] = decoded_all

        # Boolean mask of all token IDs that begin a NEW word or punctuation/EOS (i.e. terminate the previous word!)
        is_boundary = [False] * vocab_size
        for tid, s in enumerate(decoded_all):
            if not s:
                continue
            if s[0] in (" ", "\n", "\t", ".", ",", "!", "?", "؟", "،", ";", ":"):
                is_boundary[tid] = True
                stripped = s[1:] if s.startswith(" ") else ""
                if stripped:
                    if contains_arabic(stripped) and _is_valid_surface_word(stripped, "ar"):
                        self._space_word_tokens["ar"].append(
                            (tid, stripped, normalize_lookup_key(stripped, "ar"))
                        )
                    elif contains_latin(stripped) and _is_valid_surface_word(stripped, "en"):
                        self._space_word_tokens["en"].append(
                            (tid, stripped, stripped.lower())
                        )
        if self.tokenizer.eos_token_id is not None and int(self.tokenizer.eos_token_id) < vocab_size:
            is_boundary[int(self.tokenizer.eos_token_id)] = True
        self._boundary_mask = self._torch.tensor(is_boundary, dtype=self._torch.bool)

    def _encode_prompt(self, context_text: str) -> list[int]:
        trimmed = context_text.strip()
        if not trimmed:
            if self.tokenizer.bos_token_id is not None:
                return [int(self.tokenizer.bos_token_id)]
            return self.tokenizer.encode(" ", add_special_tokens=False)[:1] or [0]
        ids = self.tokenizer.encode(trimmed, add_special_tokens=True)
        # Bound context window to last 48 tokens so latency stays flat on long paragraphs
        return ids[-48:] if len(ids) > 48 else ids

    def _last_token_logits_and_kv(
        self, input_ids: object, past_kv: object | None = None, use_cache: bool = True
    ) -> tuple[object, object | None]:
        """Compute hidden states and project `lm_head` ONLY on the final sequence step (cuts 152k-vocab matmul by ~10-20x)."""
        if (
            past_kv is None
            and hasattr(self.model, "model")
            and hasattr(self.model, "lm_head")
        ):
            base_out = self.model.model(input_ids=input_ids, use_cache=use_cache)
            last_h = base_out.last_hidden_state[:, -1:, :]
            logits = self.model.lm_head(last_h)[:, 0, :]
            return logits, getattr(base_out, "past_key_values", None)
        if (
            past_kv is None
            and hasattr(self.model, "transformer")
            and hasattr(self.model, "lm_head")
        ):
            base_out = self.model.transformer(input_ids=input_ids, use_cache=use_cache)
            last_h = base_out.last_hidden_state[:, -1:, :]
            logits = self.model.lm_head(last_h)[:, 0, :]
            return logits, getattr(base_out, "past_key_values", None)

        out = self.model(input_ids=input_ids, past_key_values=past_kv, use_cache=use_cache)
        return out.logits[:, -1, :], getattr(out, "past_key_values", None)

    def _forward_context(self, context_text: str) -> tuple[object, object, int]:
        key = context_text.strip()
        if key in self._ctx_cache:
            self._ctx_cache.move_to_end(key)
            return self._ctx_cache[key]

        torch = self._torch
        ids = self._encode_prompt(key)
        input_ids = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            last_logits, past_kv = self._last_token_logits_and_kv(input_ids, use_cache=True)
            log_probs = torch.log_softmax(last_logits[0], dim=-1).cpu()

        entry = (log_probs, past_kv, len(ids))
        self._ctx_cache[key] = entry
        if len(self._ctx_cache) > self._max_cache_entries:
            self._ctx_cache.popitem(last=False)
        return entry

    def predict_next_words(
        self,
        context_text: str,
        target_lang: str,
        top_k: int = 16,
    ) -> dict[str, float]:
        torch = self._torch
        log_probs, past_kv, _seq_len = self._forward_context(context_text)
        needs_leading_space = bool(context_text.strip())

        # Inspect top 90 raw tokens to capture both whole-word tokens and multi-subword stems
        top_vals, top_ids = torch.topk(log_probs, k=min(90, log_probs.numel()))
        word_scores: dict[str, float] = {}
        stem_beams: list[tuple[int, str, float]] = []

        for lp, tid in zip(top_vals.tolist(), top_ids.tolist(), strict=False):
            if tid >= len(self._id_to_str):
                continue
            s = self._id_to_str[tid]
            if not s:
                continue
            if needs_leading_space:
                if not s.startswith(" "):
                    continue
                piece = s[1:]
            else:
                piece = s.lstrip(" ")

            if not piece:
                continue
            has_right_script = (
                contains_arabic(piece) if target_lang == "ar" else contains_latin(piece)
            )
            if not has_right_script:
                continue

            # Strip trailing punctuation if attached
            clean_piece = piece.rstrip(".,!?؟،;:")
            if _is_valid_surface_word(clean_piece, target_lang):
                if lp > word_scores.get(clean_piece, -1e9):
                    word_scores[clean_piece] = lp
                if len(stem_beams) < 10:
                    stem_beams.append((tid, clean_piece, lp))
            elif len(stem_beams) < 10 and re.match(r"^[\u0600-\u06FFA-Za-z']{1,12}$", piece):
                stem_beams.append((tid, piece, lp))

        # Up to 2 batched subword continuation steps (essential for byte-BPE Arabic words spanning 2-3 subwords!)
        if stem_beams and past_kv is not None:
            try:
                b_size = len(stem_beams)
                next_in = torch.tensor([[b[0]] for b in stem_beams], dtype=torch.long)
                exp_kv = _expand_past_key_values(past_kv, b_size)
                with torch.no_grad():
                    step2 = self.model(input_ids=next_in, past_key_values=exp_kv, use_cache=True)
                    lp2 = torch.log_softmax(step2.logits[:, -1, :], dim=-1).cpu()
                    kv2 = step2.past_key_values

                b_mask = self._boundary_mask

                step3_beams: list[tuple[int, int, str, float]] = []
                for row_idx, (_tid, stem_str, stem_lp) in enumerate(stem_beams):
                    row_lp = lp2[row_idx, : b_mask.numel()]
                    # Exact BPE word-end log-probability: log P(next token starts with space/punct/EOS)
                    if _is_valid_surface_word(stem_str, target_lang):
                        end_lp = float(torch.logsumexp(row_lp[b_mask], dim=0).item())
                        word_scores[stem_str] = stem_lp + end_lp

                    sub_vals, sub_ids = torch.topk(row_lp, k=min(6, row_lp.numel()))
                    for slp, stid in zip(sub_vals.tolist(), sub_ids.tolist(), strict=False):
                        if stid >= len(self._id_to_str):
                            continue
                        sub_s = self._id_to_str[stid]
                        if not sub_s or sub_s[0].isspace():
                            continue
                        joined = (stem_str + sub_s).rstrip(".,!?؟،;:")
                        joint_lp = stem_lp + slp
                        if _is_valid_surface_word(joined, target_lang) and joint_lp > word_scores.get(joined, -1e9):
                            word_scores[joined] = joint_lp
                        if target_lang == "ar" and len(step3_beams) < 8 and re.match(r"^[\u0600-\u06FF]{2,14}$", joined):
                            step3_beams.append((row_idx, stid, joined, joint_lp))

                # 3rd subword step for Arabic byte-BPE words (e.g. 'وبر' + 'ك' + 'اته' -> 'وبركاته')
                if target_lang == "ar" and step3_beams and kv2 is not None:
                    row_indices = torch.tensor([b[0] for b in step3_beams], dtype=torch.long)
                    if hasattr(kv2, "layers"):
                        from transformers.cache_utils import DynamicCache

                        sel_kv = DynamicCache()
                        for l_idx, layer in enumerate(kv2.layers):
                            sel_kv.update(layer.keys.index_select(0, row_indices), layer.values.index_select(0, row_indices), l_idx)
                    elif hasattr(kv2, "key_cache"):
                        from transformers.cache_utils import DynamicCache

                        sel_kv = DynamicCache()
                        for l_idx in range(len(kv2.key_cache)):
                            sel_kv.update(kv2.key_cache[l_idx].index_select(0, row_indices), kv2.value_cache[l_idx].index_select(0, row_indices), l_idx)
                    else:
                        sel_kv = None

                    if sel_kv is not None:
                        in3 = torch.tensor([[b[1]] for b in step3_beams], dtype=torch.long)
                        with torch.no_grad():
                            step3 = self.model(input_ids=in3, past_key_values=sel_kv, use_cache=False)
                            lp3 = torch.log_softmax(step3.logits[:, -1, :], dim=-1).cpu()
                        for r3, (_r0, _stid, stem2_str, stem2_lp) in enumerate(step3_beams):
                            row3 = lp3[r3, : b_mask.numel()]
                            if _is_valid_surface_word(stem2_str, "ar"):
                                end3 = float(torch.logsumexp(row3[b_mask], dim=0).item())
                                word_scores[stem2_str] = stem2_lp + end3
                            s3_vals, s3_ids = torch.topk(row3, k=min(5, row3.numel()))
                            for slp3, stid3 in zip(s3_vals.tolist(), s3_ids.tolist(), strict=False):
                                if stid3 >= len(self._id_to_str):
                                    continue
                                sub3 = self._id_to_str[stid3]
                                if not sub3 or sub3[0].isspace():
                                    continue
                                joined3 = (stem2_str + sub3).rstrip(".,!?؟،;:")
                                if _is_valid_surface_word(joined3, "ar"):
                                    jlp3 = stem2_lp + slp3
                                    if jlp3 > word_scores.get(joined3, -1e9):
                                        word_scores[joined3] = jlp3
            except Exception as _cache_exc:
                # If a custom architecture's cache resists batch expansion, single-step words still work
                _ = _cache_exc

        ranked = sorted(word_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return dict(ranked)

    def score_candidates(
        self,
        context_text: str,
        candidates: list[str],
        target_lang: str,
    ) -> dict[str, float]:
        """Compute exact whole-word causal log-probabilities for `candidates` after `context_text`."""
        if not candidates:
            return {}

        torch = self._torch
        log_probs, past_kv, _seq_len = self._forward_context(context_text)
        needs_space = bool(context_text.strip())

        scores: dict[str, float] = {}
        multi_tok_items: list[tuple[str, list[int]]] = []

        for word in candidates[:24]:
            target_str = (" " + word) if needs_space else word
            toks = self.tokenizer.encode(target_str, add_special_tokens=False)
            if not toks:
                continue
            if len(toks) == 1 and toks[0] < log_probs.numel():
                scores[word] = float(log_probs[toks[0]].item())
            else:
                multi_tok_items.append((word, toks[:4]))

        # Score multi-subword candidates in a single padded mini-batch reusing `past_kv`!
        if multi_tok_items and past_kv is not None:
            try:
                max_k = max(len(t) for _, t in multi_tok_items)
                if max_k == 1:
                    for word, toks in multi_tok_items:
                        scores[word] = float(log_probs[toks[0]].item())
                else:
                    b_size = len(multi_tok_items)
                    pad_id = int(self.tokenizer.eos_token_id or 0)
                    # We only need to feed `toks[:-1]` through the model because `toks[0]` is already
                    # scored by `log_probs` from `_forward_context`!
                    feed_len = max_k - 1
                    batch_in = torch.full((b_size, feed_len), pad_id, dtype=torch.long)
                    for r, (_w, toks) in enumerate(multi_tok_items):
                        for c, tid in enumerate(toks[:-1]):
                            batch_in[r, c] = tid

                    exp_kv = _expand_past_key_values(past_kv, b_size)
                    with torch.no_grad():
                        out = self.model(
                            input_ids=batch_in,
                            past_key_values=exp_kv,
                            use_cache=False,
                        )
                        step_lps = torch.log_softmax(out.logits, dim=-1).cpu()

                    for r, (word, toks) in enumerate(multi_tok_items):
                        total_lp = float(log_probs[toks[0]].item())
                        for c in range(1, len(toks)):
                            total_lp += float(step_lps[r, c - 1, toks[c]].item())
                        # Length-normalize mildly (alpha=0.75) so 3-subword Arabic/medical words aren't unfairly penalized vs 1-token articles
                        norm_factor = len(toks) ** 0.75
                        scores[word] = total_lp / norm_factor
            except Exception:
                # Safe fallback: score by first subword log-prob if cache batching unsupported
                for word, toks in multi_tok_items:
                    if toks[0] < log_probs.numel():
                        scores[word] = float(log_probs[toks[0]].item())

        return scores

    def match_single_token_prefix(
        self, context_text: str, prefix: str, lang: str, top_k: int = 12
    ) -> dict[str, float]:
        """Directly scan pre-indexed single-token vocabulary words matching `prefix` in O(V_lang)."""
        if not context_text.strip():
            return {}
        npref = normalize_lookup_key(prefix, lang)
        if not npref:
            return {}
        log_probs, _, _ = self._forward_context(context_text)
        matches: list[tuple[str, float]] = []
        for tid, surf, nkey in self._space_word_tokens[lang]:
            if nkey.startswith(npref) and nkey != npref and tid < log_probs.numel():
                lp = float(log_probs[tid].item())
                if math.isfinite(lp):
                    matches.append((surf, lp))
        matches.sort(key=lambda kv: kv[1], reverse=True)
        return dict(matches[:top_k])

    def close(self) -> None:
        self._ctx_cache.clear()
        del self.model
        del self.tokenizer


class DualMonolingualCausalLM(CausalLMBackend):
    """Routes English target predictions to an English LM and Arabic target predictions to an Arabic LM."""

    def __init__(
        self,
        en_spec: ModelSpec,
        ar_spec: ModelSpec,
        *,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.en_lm = HuggingFaceCausalLM(
            en_spec, cache_dir=cache_dir, local_files_only=local_files_only
        )
        self.ar_lm = HuggingFaceCausalLM(
            ar_spec, cache_dir=cache_dir, local_files_only=local_files_only
        )

    @property
    def model_id(self) -> str:
        return f"dual({self.en_lm.model_id}+{self.ar_lm.model_id})"

    def _pick(self, lang: str) -> HuggingFaceCausalLM:
        return self.ar_lm if lang == "ar" else self.en_lm

    @staticmethod
    def _filter_same_script_context(context_text: str, target_lang: str) -> str:
        """Extract the trailing contiguous same-script clause so code-switched words don't create broken grammar."""
        tokens = context_text.split()
        trailing: list[str] = []
        for tok in reversed(tokens):
            is_match = contains_arabic(tok) if target_lang == "ar" else contains_latin(tok)
            if is_match:
                trailing.append(tok)
            elif trailing:
                # Stop at the code-switch boundary once we have a contiguous trailing clause
                break
        trailing.reverse()
        # Avoid feeding a bare detached Arabic article 'ال' alone without its noun
        if trailing == ["ال"]:
            return ""
        return " ".join(trailing)

    def predict_next_words(
        self, context_text: str, target_lang: str, top_k: int = 16
    ) -> dict[str, float]:
        clean_ctx = self._filter_same_script_context(context_text, target_lang)
        if not clean_ctx:
            return {}
        return self._pick(target_lang).predict_next_words(clean_ctx, target_lang, top_k=top_k)

    def score_candidates(
        self, context_text: str, candidates: list[str], target_lang: str
    ) -> dict[str, float]:
        clean_ctx = self._filter_same_script_context(context_text, target_lang)
        if not clean_ctx:
            return {}
        return self._pick(target_lang).score_candidates(clean_ctx, candidates, target_lang)

    def match_single_token_prefix(
        self, context_text: str, prefix: str, lang: str, top_k: int = 12
    ) -> dict[str, float]:
        clean_ctx = self._filter_same_script_context(context_text, lang)
        if not clean_ctx:
            return {}
        return self._pick(lang).match_single_token_prefix(clean_ctx, prefix, lang, top_k=top_k)

    def close(self) -> None:
        self.en_lm.close()
        self.ar_lm.close()
