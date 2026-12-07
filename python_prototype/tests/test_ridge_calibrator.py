"""Unit tests for RidgeCalibrator, MAD outlier rejection, and profile JSON serialization."""

import math
import random

import pytest
from eye_assist_gaze.feature_engineering import extract_features
from eye_assist_gaze.mock_source import (
    evaluate_unseen_grid_points,
    generate_synthetic_face_features,
    standard_calibration_grid,
)
from eye_assist_gaze.models import CalibrationProfile
from eye_assist_gaze.ridge_calibrator import RidgeCalibrator, predict_from_profile


def test_calibration_generalizes_to_unseen_targets_with_head_pose_variation() -> None:
    rng = random.Random(7)
    cal = RidgeCalibrator()
    ts = 1_000_000

    for tx, ty in standard_calibration_grid(9):
        frames = []
        for _ in range(15):
            ts += 33
            frames.append(
                generate_synthetic_face_features(
                    tx,
                    ty,
                    ts,
                    head_yaw=rng.uniform(-0.12, 0.12),
                    head_pitch=rng.uniform(-0.08, 0.08),
                    noise_std=0.005,
                    rng=rng,
                )
            )
        assert cal.add_target_frames(tx, ty, frames) == 15

    profile, report = cal.fit()
    assert report.is_acceptable
    assert report.mean_normalized_error < 0.05

    # Verify accuracy on 12 unseen targets with varying head pose
    errs = []
    for ux, uy in evaluate_unseen_grid_points():
        ts += 33
        raw = generate_synthetic_face_features(
            ux,
            uy,
            ts,
            head_yaw=rng.uniform(-0.10, 0.10),
            head_pitch=rng.uniform(-0.07, 0.07),
            noise_std=0.003,
            rng=rng,
        )
        px, py = predict_from_profile(profile, extract_features(raw).vector)
        errs.append(math.hypot(px - ux, py - uy))

    mean_unseen_err = sum(errs) / len(errs)
    assert mean_unseen_err < 0.04


def test_mad_outlier_rejection_resists_corrupted_calibration_frames() -> None:
    rng = random.Random(99)
    cal = RidgeCalibrator()
    ts = 2_000_000

    for tx, ty in standard_calibration_grid(9):
        frames = [
            generate_synthetic_face_features(tx, ty, ts + i * 33, noise_std=0.002, rng=rng)
            for i in range(12)
        ]
        # Inject 2 wild saccade outliers (user briefly looked away)
        frames.append(generate_synthetic_face_features(1.0 - tx, 1.0 - ty, ts + 500, rng=rng))
        frames.append(generate_synthetic_face_features(1.0 - tx, 1.0 - ty, ts + 533, rng=rng))
        ts += 1000
        cal.add_target_frames(tx, ty, frames)

    _profile, report = cal.fit()
    assert report.is_acceptable
    assert report.mean_normalized_error < 0.04
    assert report.valid_samples_used < 9 * 14  # Outliers were dropped


def test_profile_json_roundtrip() -> None:
    rng = random.Random(11)
    cal = RidgeCalibrator()
    for tx, ty in standard_calibration_grid(5):
        frames = [
            generate_synthetic_face_features(tx, ty, 1000 + i * 33, noise_std=0.002, rng=rng)
            for i in range(10)
        ]
        cal.add_target_frames(tx, ty, frames)

    profile, _ = cal.fit(metadata={"patientId": "demo"})
    restored = CalibrationProfile.from_json(profile.to_json())
    assert restored.weights_x == pytest.approx(profile.weights_x)
    assert restored.weights_y == pytest.approx(profile.weights_y)
    assert restored.metadata["patientId"] == "demo"


def test_calibration_requires_at_least_four_targets() -> None:
    cal = RidgeCalibrator()
    for tx, ty in [(0.1, 0.1), (0.9, 0.1), (0.5, 0.5)]:
        cal.add_target_frames(tx, ty, [generate_synthetic_face_features(tx, ty, 1000)])
    with pytest.raises(ValueError, match="At least 4"):
        cal.fit()
