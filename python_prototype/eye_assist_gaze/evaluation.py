"""Accuracy & performance evaluation metrics for EyeAssist unseen-target testing."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TargetObservation:
    """Single unseen-target accuracy and stationary-jitter measurement."""

    target_x: float
    target_y: float
    predicted_x: float
    predicted_y: float
    sample_count: int
    jitter_std_norm: float | None = None
    jitter_std_px: float | None = None


@dataclass(frozen=True)
class EvaluationSummary:
    """Comprehensive accuracy & runtime metrics required for Phase 1 reporting."""

    targets_evaluated: int
    screen_width_px: int
    screen_height_px: int
    mean_norm_error: float
    median_norm_error: float
    p95_norm_error: float
    mean_norm_error_x: float
    mean_norm_error_y: float
    mean_pixel_error: float
    median_pixel_error: float
    p95_pixel_error: float
    mean_fps: float | None = None
    mean_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    mean_fixation_jitter_norm: float | None = None
    mean_fixation_jitter_px: float | None = None
    device_info: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "targetsEvaluated": self.targets_evaluated,
            "screenResolutionPx": {
                "width": self.screen_width_px,
                "height": self.screen_height_px,
            },
            "normalizedError": {
                "mean": round(self.mean_norm_error, 6),
                "median": round(self.median_norm_error, 6),
                "p95": round(self.p95_norm_error, 6),
                "meanX": round(self.mean_norm_error_x, 6),
                "meanY": round(self.mean_norm_error_y, 6),
            },
            "pixelError": {
                "mean": round(self.mean_pixel_error, 2),
                "median": round(self.median_pixel_error, 2),
                "p95": round(self.p95_pixel_error, 2),
            },
            "fixationStability": {
                "meanJitterNorm": (
                    round(self.mean_fixation_jitter_norm, 6)
                    if self.mean_fixation_jitter_norm is not None
                    else None
                ),
                "meanJitterPx": (
                    round(self.mean_fixation_jitter_px, 2)
                    if self.mean_fixation_jitter_px is not None
                    else None
                ),
            },
            "performance": {
                "meanFps": round(self.mean_fps, 2) if self.mean_fps is not None else None,
                "meanLatencyMs": (
                    round(self.mean_latency_ms, 2) if self.mean_latency_ms is not None else None
                ),
                "p95LatencyMs": (
                    round(self.p95_latency_ms, 2) if self.p95_latency_ms is not None else None
                ),
            },
            "deviceInfo": self.device_info,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_json_dict(), indent=2)


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile (matching numpy.percentile default)."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def compute_evaluation_summary(
    observations: Sequence[TargetObservation],
    *,
    screen_width_px: int,
    screen_height_px: int,
    frame_latencies_ms: Sequence[float] = (),
    measured_fps: float | None = None,
    device_info: dict[str, Any] | None = None,
) -> EvaluationSummary:
    """Compute mean, median, and 95th percentile errors in normalized & pixel space."""
    if not observations:
        raise ValueError("At least one TargetObservation is required.")

    norm_euc: list[float] = []
    norm_x: list[float] = []
    norm_y: list[float] = []
    pix_euc: list[float] = []

    for obs in observations:
        dx = abs(obs.predicted_x - obs.target_x)
        dy = abs(obs.predicted_y - obs.target_y)
        norm_x.append(dx)
        norm_y.append(dy)
        norm_euc.append(math.hypot(dx, dy))
        pix_euc.append(math.hypot(dx * screen_width_px, dy * screen_height_px))

    n = len(observations)
    mean_lat = (
        sum(frame_latencies_ms) / len(frame_latencies_ms) if frame_latencies_ms else None
    )
    p95_lat = percentile(frame_latencies_ms, 95.0) if frame_latencies_ms else None

    jit_norms = [o.jitter_std_norm for o in observations if o.jitter_std_norm is not None]
    jit_pxs = [o.jitter_std_px for o in observations if o.jitter_std_px is not None]
    mean_jit_norm = sum(jit_norms) / len(jit_norms) if jit_norms else None
    mean_jit_px = sum(jit_pxs) / len(jit_pxs) if jit_pxs else None

    return EvaluationSummary(
        targets_evaluated=n,
        screen_width_px=int(screen_width_px),
        screen_height_px=int(screen_height_px),
        mean_norm_error=sum(norm_euc) / n,
        median_norm_error=percentile(norm_euc, 50.0),
        p95_norm_error=percentile(norm_euc, 95.0),
        mean_norm_error_x=sum(norm_x) / n,
        mean_norm_error_y=sum(norm_y) / n,
        mean_pixel_error=sum(pix_euc) / n,
        median_pixel_error=percentile(pix_euc, 50.0),
        p95_pixel_error=percentile(pix_euc, 95.0),
        mean_fps=measured_fps,
        mean_latency_ms=mean_lat,
        p95_latency_ms=p95_lat,
        mean_fixation_jitter_norm=mean_jit_norm,
        mean_fixation_jitter_px=mean_jit_px,
        device_info=dict(device_info or {}),
    )
