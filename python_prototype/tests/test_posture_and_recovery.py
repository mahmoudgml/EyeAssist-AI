"""Tests for v2 posture invariance, talking, head tilt, squint, drift, re-entry, and versioning."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest
from eye_assist_gaze.engine import GazeEngine
from eye_assist_gaze.feature_engineering import extract_features
from eye_assist_gaze.mock_source import (
    evaluate_unseen_grid_points,
    generate_synthetic_face_features,
    standard_calibration_grid,
)
from eye_assist_gaze.models import (
    CURRENT_PROFILE_VERSION,
    CalibrationProfile,
    GazeTrackerConfig,
    RawFaceFeatures,
    TrackingState,
)
from eye_assist_gaze.ridge_calibrator import RidgeCalibrator, predict_from_profile


def _fit_stationary_head_profile(include_center_tolerance: bool = False) -> CalibrationProfile:
    """Fit calibration for a user who cannot move their head (0.0 head motion)."""
    rng = random.Random(2026)
    cal = RidgeCalibrator()
    ts = 10_000
    for tx, ty in standard_calibration_grid(
        9, include_center_tolerance=include_center_tolerance
    ):
        frames = [
            generate_synthetic_face_features(
                tx,
                ty,
                ts + i * 33,
                head_yaw=0.0,
                head_pitch=0.0,
                head_roll=0.0,
                face_shift_x=0.0,
                face_shift_y=0.0,
                noise_std=0.002,
                rng=rng,
            )
            for i in range(12)
        ]
        ts += 500
        cal.add_target_frames(tx, ty, frames)
    profile, report = cal.fit()
    assert report.is_acceptable
    assert profile.version == CURRENT_PROFILE_VERSION
    return profile


def test_stationary_head_user_works_and_resists_small_posture_shifts() -> None:
    """Calibrating with zero head motion must work accurately and NOT blow up on 3-4% posture shifts."""
    profile = _fit_stationary_head_profile(include_center_tolerance=False)
    optional_tol_profile = _fit_stationary_head_profile(include_center_tolerance=True)
    assert optional_tol_profile.version == CURRENT_PROFILE_VERSION

    # Test unseen targets AFTER shifting face position by +4% X, -4% Y, and +10% camera zoom
    errs = []
    for ux, uy in evaluate_unseen_grid_points():
        raw = generate_synthetic_face_features(
            ux,
            uy,
            timestamp_ms=50_000,
            face_shift_x=0.04,
            face_shift_y=-0.04,
            distance_scale=1.10,
        )
        px, py = predict_from_profile(profile, extract_features(raw).vector)
        errs.append(math.hypot(px - ux, py - uy))

    assert sum(errs) / len(errs) < 0.025


def test_talking_jaw_pitch_perturbation_has_zero_gaze_shift() -> None:
    """Jaw motion while talking alters head_pitch in MediaPipe; v2 must remain 100% invariant."""
    profile = _fit_stationary_head_profile()
    engine = GazeEngine(profile=profile)

    silent = generate_synthetic_face_features(0.65, 0.35, timestamp_ms=1000, head_pitch=0.0)
    talking = generate_synthetic_face_features(0.65, 0.35, timestamp_ms=1033, head_pitch=0.35)

    p_silent = predict_from_profile(profile, extract_features(silent).vector)
    p_talking = predict_from_profile(profile, extract_features(talking).vector)
    assert p_silent[0] == pytest.approx(p_talking[0], abs=1e-9)
    assert p_silent[1] == pytest.approx(p_talking[1], abs=1e-9)

    g1 = engine.process_frame(silent)
    g2 = engine.process_frame(talking)
    assert g1.state == TrackingState.TRACKING
    assert g2.state == TrackingState.TRACKING
    assert g2.confidence > 0.80


def test_head_tilt_roll_invariance() -> None:
    """Rigid 2D head tilt (roll) of +/-10 deg should keep local iris coordinates and gaze accurate."""
    profile = _fit_stationary_head_profile()
    upright = generate_synthetic_face_features(0.30, 0.70, timestamp_ms=1000, head_roll=0.0)
    tilted = generate_synthetic_face_features(0.30, 0.70, timestamp_ms=1033, head_roll=0.18)

    f_up = extract_features(upright).vector
    f_tilt = extract_features(tilted).vector

    # Local binocular eye features 0..1 must match identically under pure 2D rotation
    for idx in range(2):
        assert f_up[idx] == pytest.approx(f_tilt[idx], abs=1e-6)

    px, py = predict_from_profile(profile, f_tilt)
    assert math.hypot(px - 0.30, py - 0.70) < 0.03


def test_squinting_and_eye_opening_never_interpreted_as_gaze_movement() -> None:
    """Varying eyelid opening (wide open vs squint) must NOT shift predicted gaze coordinates."""
    profile = _fit_stationary_head_profile()
    wide_open = generate_synthetic_face_features(
        0.50, 0.25, timestamp_ms=1000, eye_opening_scale=1.35
    )
    squinting = generate_synthetic_face_features(
        0.50, 0.25, timestamp_ms=1033, eye_opening_scale=0.45
    )

    p_open = predict_from_profile(profile, extract_features(wide_open).vector)
    p_squint = predict_from_profile(profile, extract_features(squinting).vector)
    assert p_open[0] == pytest.approx(p_squint[0], abs=1e-9)
    assert p_open[1] == pytest.approx(p_squint[1], abs=1e-9)

    # Physical slit closure (< min_eye_aspect_ratio) is caught as BLINKING even if blendshape=0
    engine = GazeEngine(profile=profile)
    engine.process_frame(wide_open)
    nearly_closed = generate_synthetic_face_features(
        0.50, 0.95, timestamp_ms=1066, eye_opening_scale=0.15, blink_left=0.10, blink_right=0.10
    )
    out = engine.process_frame(nearly_closed)
    assert out.state == TrackingState.BLINKING


def test_face_loss_resets_filter_and_suppresses_reentry_edge_transients() -> None:
    """Walking away and returning must suppress initial clipped border frames and snap cleanly."""
    profile = _fit_stationary_head_profile()
    engine = GazeEngine(
        config=GazeTrackerConfig(reentry_settle_frames=3),
        profile=profile,
    )

    # Steady tracking at (0.20, 0.20)
    g_before = engine.process_frame(generate_synthetic_face_features(0.20, 0.20, 1000))
    assert g_before.state == TrackingState.TRACKING

    # User walks away for 10 seconds
    g_lost = engine.process_frame(RawFaceFeatures(timestamp_ms=11_000, face_detected=False))
    assert g_lost.state == TrackingState.NO_FACE_DETECTED
    assert g_lost.confidence == 0.0

    # Frame 1 & 2 of re-entry have wild camera-border distortion -> must be suppressed
    g_settle1 = engine.process_frame(generate_synthetic_face_features(0.99, 0.01, 11_033))
    g_settle2 = engine.process_frame(generate_synthetic_face_features(0.01, 0.99, 11_066))
    assert g_settle1.state == TrackingState.LOW_LIGHT_OR_OCCLUDED
    assert g_settle2.state == TrackingState.LOW_LIGHT_OR_OCCLUDED
    assert g_settle1.confidence <= 0.25
    assert g_settle2.x == g_before.x and g_settle2.y == g_before.y

    # Frame 3 is settled at (0.80, 0.75) -> filter resets and snaps directly without border lag!
    g_recovered = engine.process_frame(generate_synthetic_face_features(0.80, 0.75, 11_100))
    assert g_recovered.state == TrackingState.TRACKING
    assert abs(g_recovered.x - 0.80) < 0.03
    assert abs(g_recovered.y - 0.75) < 0.03
    assert g_recovered.confidence > 0.80


def test_posture_drift_state_blocks_selection_and_recovers_on_return() -> None:
    """Sustained or severe posture shift emits POSTURE_DRIFT with low confidence and clear reason."""
    profile = _fit_stationary_head_profile()
    engine = GazeEngine(
        config=GazeTrackerConfig(posture_drift_sustain_ms=1000),
        profile=profile,
    )

    # Normal seated position
    g_ok = engine.process_frame(generate_synthetic_face_features(0.50, 0.50, 1000))
    assert g_ok.state == TrackingState.TRACKING

    # Moderate drift (>14% frame shift = ratio ~1.28) sustained past 1000 ms
    g_warn_early = engine.process_frame(
        generate_synthetic_face_features(0.50, 0.50, 1500, face_shift_y=0.18)
    )
    assert g_warn_early.state == TrackingState.TRACKING  # Not yet sustained 1000ms

    g_drifted = engine.process_frame(
        generate_synthetic_face_features(0.50, 0.50, 2600, face_shift_y=0.18)
    )
    assert g_drifted.state == TrackingState.POSTURE_DRIFT
    assert g_drifted.confidence <= 0.25  # Safe: below virtual keyboard threshold
    assert engine.last_drift_reason is not None
    assert "recalibrate" in engine.last_drift_reason.lower()

    # User returns to normal seated posture -> automatic recovery without recalibrating!
    g_returned = engine.process_frame(
        generate_synthetic_face_features(0.50, 0.50, 2700, face_shift_y=0.01)
    )
    assert g_returned.state == TrackingState.TRACKING
    assert g_returned.confidence > 0.80
    assert engine.last_drift_reason is None


def test_rejects_incompatible_v1_and_v2_profiles_and_preserves_baselines() -> None:
    """Loading old v1/v2 profiles must raise ValueError; Run #1 & Run #2 backups must remain intact."""
    repo_root = Path(__file__).resolve().parents[2]
    run1_cal = repo_root / "reports" / "run1_baseline" / "calibration_profile_run1.json"
    run1_eval = repo_root / "reports" / "run1_baseline" / "webcam_eval_report_run1.json"
    run2_cal = repo_root / "reports" / "run2_improved" / "calibration_profile_run2.json"
    run2_eval = repo_root / "reports" / "run2_improved" / "webcam_eval_report_run2.json"

    assert run1_cal.exists() and run1_eval.exists(), "Run #1 baseline files must remain intact"
    assert run2_cal.exists() and run2_eval.exists(), "Run #2 baseline files must remain intact"

    v1_text = run1_cal.read_text(encoding="utf-8")
    v2_text = run2_cal.read_text(encoding="utf-8")
    assert json.loads(v1_text)["version"] == 1
    assert json.loads(v2_text)["version"] == 2

    with pytest.raises(ValueError, match="Incompatible calibration profile version 1"):
        CalibrationProfile.from_json(v1_text)
    with pytest.raises(ValueError, match="Incompatible calibration profile version 2"):
        CalibrationProfile.from_json(v2_text)
