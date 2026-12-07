"""Unit tests for unseen-target evaluation metrics (mean, median, P95, pixels, latency)."""

import math

import pytest
from eye_assist_gaze.evaluation import (
    TargetObservation,
    compute_evaluation_summary,
    percentile,
)


def test_percentile_interpolation() -> None:
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert math.isclose(percentile(vals, 50.0), 30.0)
    assert math.isclose(percentile(vals, 0.0), 10.0)
    assert math.isclose(percentile(vals, 100.0), 50.0)
    assert math.isclose(percentile(vals, 95.0), 48.0)


def test_evaluation_summary_computes_normalized_and_pixel_metrics() -> None:
    obs = [
        TargetObservation(0.2, 0.2, 0.23, 0.24, 20),  # norm=0.05, px(1000x1000)=50
        TargetObservation(0.5, 0.5, 0.50, 0.50, 20),  # norm=0.00, px=0
        TargetObservation(0.8, 0.8, 0.70, 0.80, 20),  # norm=0.10, px=100
    ]
    summary = compute_evaluation_summary(
        obs,
        screen_width_px=1000,
        screen_height_px=1000,
        frame_latencies_ms=[10.0, 12.0, 20.0],
        measured_fps=29.5,
        device_info={"device": "unit_test"},
    )

    assert summary.targets_evaluated == 3
    assert summary.mean_norm_error == pytest.approx(0.05, abs=1e-6)
    assert summary.median_norm_error == pytest.approx(0.05, abs=1e-6)
    assert summary.p95_norm_error == pytest.approx(0.095, abs=1e-6)
    assert summary.mean_pixel_error == pytest.approx(50.0, abs=1e-4)
    assert summary.median_pixel_error == pytest.approx(50.0, abs=1e-4)
    assert summary.p95_pixel_error == pytest.approx(95.0, abs=1e-4)
    assert summary.mean_fps == pytest.approx(29.5)
    assert summary.mean_latency_ms == pytest.approx(14.0)


def test_evaluation_requires_observations() -> None:
    with pytest.raises(ValueError):
        compute_evaluation_summary([], screen_width_px=1000, screen_height_px=1000)
