"""Tests for v3 binocular noise suppression, stationary fixation stability, and fast saccades."""

from __future__ import annotations

import math
import random

from eye_assist_gaze.engine import GazeEngine
from eye_assist_gaze.feature_engineering import extract_features
from eye_assist_gaze.mock_source import (
    generate_synthetic_face_features,
    standard_calibration_grid,
)
from eye_assist_gaze.models import GazeTrackerConfig, RawFaceFeatures, TrackingState
from eye_assist_gaze.ridge_calibrator import RidgeCalibrator


def _fit_noisy_binocular_profile():
    """Fit calibration when left & right irises have independent frame-to-frame noise."""
    rng = random.Random(303)
    cal = RidgeCalibrator()
    ts = 1_000
    for tx, ty in standard_calibration_grid(9):
        frames = [
            generate_synthetic_face_features(
                tx, ty, ts + i * 33, noise_std=0.012, rng=rng
            )
            for i in range(18)
        ]
        ts += 800
        cal.add_target_frames(tx, ty, frames)
    profile, report = cal.fit()
    assert report.is_acceptable
    return profile


def test_binocular_fusion_reduces_independent_per_eye_jitter() -> None:
    """Fusing left & right eyes before regression reduces variance by ~50% (1/sqrt(2) std)."""
    rng = random.Random(77)
    bino_v_samples = []
    single_eye_v_samples = []

    for i in range(200):
        raw = generate_synthetic_face_features(
            0.50, 0.50, 1000 + i * 33, noise_std=0.015, rng=rng
        )
        feats = extract_features(raw)
        bino_v_samples.append(feats.vector[1])
        # Raw single-eye vertical ratio on eye 1
        eye1_mid_y = 0.5 * (raw.eye1_outer_y + raw.eye1_inner_y)
        single_eye_v_samples.append((raw.eye1_iris_y - eye1_mid_y) / feats.eye1_width)

    mean_bino = sum(bino_v_samples) / len(bino_v_samples)
    mean_e1 = sum(single_eye_v_samples) / len(single_eye_v_samples)
    std_bino = math.sqrt(sum((v - mean_bino) ** 2 for v in bino_v_samples) / len(bino_v_samples))
    std_e1 = math.sqrt(sum((v - mean_e1) ** 2 for v in single_eye_v_samples) / len(single_eye_v_samples))

    # Theoretical binocular fusion ratio is ~0.707; verify clearly < 0.80 of single-eye jitter
    assert std_bino < std_e1 * 0.80


def test_v3_stationary_fixation_stability_is_significantly_steadier() -> None:
    """Default v3 GazeEngine (min_cutoff=0.45, beta=0.35) suppresses steady fixation jitter."""
    profile = _fit_noisy_binocular_profile()
    engine = GazeEngine(profile=profile)
    unfiltered_engine = GazeEngine(
        config=GazeTrackerConfig(smoothing_min_cutoff=50.0, smoothing_beta=0.0),
        profile=profile,
    )

    rng = random.Random(999)
    xs_smooth, ys_smooth = [], []
    xs_raw, ys_raw = [], []

    for i in range(120):
        raw = generate_synthetic_face_features(
            0.50, 0.50, 10_000 + i * 40, noise_std=0.010, rng=rng
        )
        g_s = engine.process_frame(raw)
        g_r = unfiltered_engine.process_frame(raw)
        if i >= 25:
            xs_smooth.append(g_s.x)
            ys_smooth.append(g_s.y)
            xs_raw.append(g_r.x)
            ys_raw.append(g_r.y)

    def radial_std(xs: list[float], ys: list[float]) -> float:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        return math.sqrt(sum((x - mx) ** 2 + (y - my) ** 2 for x, y in zip(xs, ys)) / len(xs))

    smooth_jitter = radial_std(xs_smooth, ys_smooth)
    raw_jitter = radial_std(xs_raw, ys_raw)

    assert smooth_jitter < raw_jitter * 0.35
    assert smooth_jitter < 0.008  # Sub-1% normalized jitter during stationary dwell


def test_v3_fast_saccade_responsiveness_vs_naive_low_cutoff() -> None:
    """Velocity-adaptive (0.45, 0.35) settles fast intentional gaze jumps quickly."""
    profile = _fit_noisy_binocular_profile()
    v3_engine = GazeEngine(
        config=GazeTrackerConfig(smoothing_min_cutoff=0.45, smoothing_beta=0.35),
        profile=profile,
    )
    sluggish_engine = GazeEngine(
        config=GazeTrackerConfig(smoothing_min_cutoff=0.45, smoothing_beta=0.02),
        profile=profile,
    )

    # Settle both engines at top-left (0.15, 0.20) for 1 second (25 frames @ 40ms)
    ts = 20_000
    for _ in range(25):
        ts += 40
        raw = generate_synthetic_face_features(0.15, 0.20, ts)
        v3_engine.process_frame(raw)
        sluggish_engine.process_frame(raw)

    # Intentional fast jump to bottom-right (0.85, 0.80): check after 6 frames (240ms)
    g_v3 = None
    g_slug = None
    for _ in range(6):
        ts += 40
        raw = generate_synthetic_face_features(0.85, 0.80, ts)
        g_v3 = v3_engine.process_frame(raw)
        g_slug = sluggish_engine.process_frame(raw)

    assert g_v3 is not None and g_slug is not None
    dist_v3 = math.hypot(g_v3.x - 0.85, g_v3.y - 0.80)
    dist_slug = math.hypot(g_slug.x - 0.85, g_slug.y - 0.80)

    assert dist_v3 < dist_slug * 0.55  # Nearly twice as close within 240ms
    assert dist_v3 < 0.09  # Reached >88% of full-screen diagonal jump in 240ms


def test_blink_and_face_loss_recovery_under_v3_filter() -> None:
    """Ensure blink hold and 3-frame re-entry recovery stay crisp under v3 smoothing."""
    profile = _fit_noisy_binocular_profile()
    engine = GazeEngine(profile=profile)

    ts = 30_000
    for _ in range(15):
        ts += 33
        steady = engine.process_frame(generate_synthetic_face_features(0.30, 0.30, ts))
    assert steady.state == TrackingState.TRACKING

    # Blink does not pull Y downward
    ts += 33
    blinked = engine.process_frame(
        generate_synthetic_face_features(0.30, 0.95, ts, blink_left=0.85, blink_right=0.85)
    )
    assert blinked.state == TrackingState.BLINKING
    assert blinked.y == steady.y

    # Face loss + 3-frame re-entry to new target (0.75, 0.70) snaps cleanly without lag
    ts += 2000
    lost = engine.process_frame(RawFaceFeatures(timestamp_ms=ts, face_detected=False))
    assert lost.state == TrackingState.NO_FACE_DETECTED

    engine.process_frame(generate_synthetic_face_features(0.05, 0.95, ts + 33))
    engine.process_frame(generate_synthetic_face_features(0.74, 0.69, ts + 66))
    rec = engine.process_frame(generate_synthetic_face_features(0.75, 0.70, ts + 100))
    assert rec.state == TrackingState.TRACKING
    assert math.hypot(rec.x - 0.75, rec.y - 0.70) < 0.04
