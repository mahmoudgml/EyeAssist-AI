"""Quantitative evaluator for EyeAssist Phase 2 candidate models.

Measures:
  - Recall@4 (both Acceptable-Set and Strict-Primary) overall and per slice
  - Mean Reciprocal Rank (MRR@4) overall and per slice
  - P50, P95, and Mean single-request CPU latency (ms)
  - Process RSS memory usage & delta (MB)
  - Cached model disk footprint (MB)
  - Isolated per-patient personalization adaptation gain (Before vs After learning)
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil

from ..core.predictor import WordPredictor
from ..core.schemas import LanguageCode, LearnEventRequest, PredictRequest
from ..core.text_processing import normalize_lookup_key
from ..personalization.store import InMemoryPersonalizationStore


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def directory_size_mb(path: str | Path | None) -> float:
    if path is None:
        return 0.0
    root = Path(path)
    if not root.exists():
        return 0.0
    total = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 2)


def current_rss_mb() -> float:
    proc = psutil.Process(os.getpid())
    return round(proc.memory_info().rss / (1024 * 1024), 2)


@dataclass
class SliceMetrics:
    count: int
    recall_at_4: float
    mrr_at_4: float
    strict_recall_at_4: float
    strict_mrr_at_4: float
    mean_latency_ms: float


def evaluate_predictor(
    predictor: WordPredictor,
    dataset_path: str | Path,
    *,
    k: int = 4,
    baseline_rss_mb: float = 0.0,
    disk_footprint_mb: float = 0.0,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    data = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    cases = data["cases"]

    # Warmup 3 calls so one-time PyTorch/tokenizer thread-pool init does not skew steady-state latency
    for warm_text in ("I want to ", "أنا محتاج ", "Please open the wi"):
        predictor.predict(PredictRequest(text=warm_text, max_suggestions=k))
    if predictor.neural_lm is not None and hasattr(predictor.neural_lm, "_ctx_cache"):
        predictor.neural_lm._ctx_cache.clear()

    latencies: list[float] = []
    slice_records: dict[str, list[tuple[float, float, float, float, float]]] = defaultdict(list)
    sample_outputs: list[dict[str, Any]] = []

    for case in cases:
        hint = LanguageCode(case.get("language_hint", "auto"))
        t0 = time.perf_counter()
        # Clear LM prompt cache before each benchmark prompt so we measure uncached real-world latency!
        if predictor.neural_lm is not None and hasattr(predictor.neural_lm, "_ctx_cache"):
            predictor.neural_lm._ctx_cache.clear()
        elif predictor.neural_lm is not None and hasattr(predictor.neural_lm, "en_lm"):
            predictor.neural_lm.en_lm._ctx_cache.clear()
            predictor.neural_lm.ar_lm._ctx_cache.clear()

        resp = predictor.predict(
            PredictRequest(
                text=case["text"],
                max_suggestions=k,
                language_hint=hint,
            )
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat_ms)

        lang = resp.target_language
        preds_norm = [normalize_lookup_key(s.text, lang) for s in resp.suggestions[:k]]
        primary_norm = normalize_lookup_key(case["primary"], lang)
        acceptable_norms = {normalize_lookup_key(w, lang) for w in case["acceptable"]}
        acceptable_norms.add(primary_norm)

        strict_rr = 0.0
        for rank_idx, pn in enumerate(preds_norm, start=1):
            if pn == primary_norm:
                strict_rr = 1.0 / rank_idx
                break

        acc_rr = 0.0
        for rank_idx, pn in enumerate(preds_norm, start=1):
            if pn in acceptable_norms:
                acc_rr = 1.0 / rank_idx
                break

        strict_hit = 1.0 if strict_rr > 0 else 0.0
        acc_hit = 1.0 if acc_rr > 0 else 0.0
        slice_records[case["slice"]].append((acc_hit, acc_rr, strict_hit, strict_rr, lat_ms))

        if len(sample_outputs) < 18 or acc_hit == 0.0:
            sample_outputs.append(
                {
                    "id": case["id"],
                    "slice": case["slice"],
                    "text": case["text"],
                    "expected": case["acceptable"],
                    "predicted": [s.text for s in resp.suggestions[:k]],
                    "hit": bool(acc_hit),
                    "latency_ms": round(lat_ms, 2),
                }
            )

    def summarize(rows: list[tuple[float, float, float, float, float]]) -> dict[str, Any]:
        n = max(len(rows), 1)
        return {
            "count": len(rows),
            "recall_at_4": round(sum(r[0] for r in rows) / n, 4),
            "mrr_at_4": round(sum(r[1] for r in rows) / n, 4),
            "strict_recall_at_4": round(sum(r[2] for r in rows) / n, 4),
            "strict_mrr_at_4": round(sum(r[3] for r in rows) / n, 4),
            "mean_latency_ms": round(sum(r[4] for r in rows) / n, 2),
        }

    all_rows = [r for rows in slice_records.values() for r in rows]
    per_slice = {sl: summarize(rows) for sl, rows in slice_records.items()}

    # Evaluate Personalization Adaptation (Cold vs Post-Learning, plus Cross-Patient Isolation!)
    pers_cases = data.get("personalization_cases", [])
    cold_hits = 0
    learned_hits = 0
    isolation_leaks = 0
    pers_store = InMemoryPersonalizationStore()
    old_store = predictor.personalization
    predictor.personalization = pers_store
    try:
        for pcase in pers_cases:
            uid = pcase["user_id"]
            hint = LanguageCode(pcase.get("language_hint", "auto"))
            exp_norm = normalize_lookup_key(pcase["expected"])
            cold_resp = predictor.predict(
                PredictRequest(text=pcase["text"], max_suggestions=k, language_hint=hint, user_id=uid)
            )
            if exp_norm in {normalize_lookup_key(s.text) for s in cold_resp.suggestions[:k]}:
                cold_hits += 1

        for pcase in pers_cases:
            uid = pcase["user_id"]
            for h_sent in pcase["history"]:
                predictor.learn(LearnEventRequest(user_id=uid, text=h_sent, selected_suggestion=True))

        for pcase in pers_cases:
            uid = pcase["user_id"]
            hint = LanguageCode(pcase.get("language_hint", "auto"))
            exp_norm = normalize_lookup_key(pcase["expected"])
            warm_resp = predictor.predict(
                PredictRequest(text=pcase["text"], max_suggestions=k, language_hint=hint, user_id=uid)
            )
            if exp_norm in {normalize_lookup_key(s.text) for s in warm_resp.suggestions[:k]}:
                learned_hits += 1

            # Verify another patient (`unrelated_patient_999`) NEVER sees `uid`'s private proper nouns
            other_resp = predictor.predict(
                PredictRequest(
                    text=pcase["text"],
                    max_suggestions=k,
                    language_hint=hint,
                    user_id="unrelated_patient_999",
                )
            )
            if pcase["expected"] in ("Mariam", "سلمى") and exp_norm in {
                normalize_lookup_key(s.text) for s in other_resp.suggestions[:k]
            }:
                isolation_leaks += 1
    finally:
        predictor.personalization = old_store

    peak_rss = current_rss_mb()
    return {
        "model_id": predictor.model_id,
        "overall": summarize(all_rows),
        "latency_ms": {
            "p50": round(_percentile(latencies, 50.0), 2),
            "p95": round(_percentile(latencies, 95.0), 2),
            "mean": round(sum(latencies) / max(len(latencies), 1), 2),
            "max": round(max(latencies) if latencies else 0.0, 2),
        },
        "resources": {
            "rss_mb_total": peak_rss,
            "rss_mb_model_delta": round(max(0.0, peak_rss - baseline_rss_mb), 2),
            "disk_footprint_mb": round(disk_footprint_mb, 2),
        },
        "per_slice": per_slice,
        "personalization": {
            "cases": len(pers_cases),
            "cold_recall_at_4": round(cold_hits / max(len(pers_cases), 1), 4),
            "learned_recall_at_4": round(learned_hits / max(len(pers_cases), 1), 4),
            "isolation_leaks": isolation_leaks,
        },
        "metadata": extra_metadata or {},
        "sample_diagnostics": sample_outputs[:24],
    }
