"""End-to-end GazeEngine tests: JSON contract, blink gating, face loss, pose drift."""

import json
import random

from eye_assist_gaze.engine import GazeEngine
from eye_assist_gaze.mock_source import (
    generate_synthetic_face_features,
    standard_calibration_grid,
)
from eye_assist_gaze.models import RawFaceFeatures, TrackingState
from eye_assist_gaze.ridge_calibrator import RidgeCalibrator


def _fit_demo_profile():
    rng = random.Random(17)
    cal = RidgeCalibrator()
    for tx, ty in standard_calibration_grid(9):
        frames = [
            generate_synthetic_face_features(tx, ty, 1000 + i * 33, noise_std=0.003, rng=rng)
            for i in range(10)
        ]
        cal.add_target_frames(tx, ty, frames)
    profile, _ = cal.fit()
    return profile


def test_engine_json_contract_matches_specification() -> None:
    engine = GazeEngine(profile=_fit_demo_profile())
    raw = generate_synthetic_face_features(0.65, 0.32, timestamp_ms=1765000000)
    gaze = engine.process_frame(raw)

    payload = json.loads(gaze.to_json())
    assert set(payload.keys()) == {"x", "y", "confidence", "timestamp"}
    assert 0.0 <= payload["x"] <= 1.0
    assert 0.0 <= payload["y"] <= 1.0
    assert 0.0 <= payload["confidence"] <= 1.0
    assert payload["timestamp"] == 1765000000
    assert abs(payload["x"] - 0.65) < 0.05
    assert abs(payload["y"] - 0.32) < 0.05
    assert payload["confidence"] > 0.8


def test_blink_holds_last_coordinate_and_flags_state() -> None:
    engine = GazeEngine(profile=_fit_demo_profile())
    steady = engine.process_frame(generate_synthetic_face_features(0.70, 0.25, timestamp_ms=1000))
    assert steady.state == TrackingState.TRACKING

    # Sudden blink with corrupted vertical target should NOT pull cursor downward
    blink_raw = generate_synthetic_face_features(
        0.70, 0.95, timestamp_ms=1033, blink_left=0.85, blink_right=0.88
    )
    during_blink = engine.process_frame(blink_raw)
    assert during_blink.state == TrackingState.BLINKING
    assert during_blink.x == steady.x
    assert during_blink.y == steady.y
    assert during_blink.confidence < 0.3


def test_no_face_sets_zero_confidence() -> None:
    engine = GazeEngine(profile=_fit_demo_profile())
    out = engine.process_frame(RawFaceFeatures(timestamp_ms=2000, face_detected=False))
    assert out.state == TrackingState.NO_FACE_DETECTED
    assert out.confidence == 0.0


def test_large_head_pose_drift_reduces_confidence() -> None:
    engine = GazeEngine(profile=_fit_demo_profile())
    normal = engine.process_frame(generate_synthetic_face_features(0.5, 0.5, timestamp_ms=1000))
    drifted = engine.process_frame(
        generate_synthetic_face_features(0.5, 0.5, timestamp_ms=1033, head_yaw=0.45, head_roll=0.30)
    )
    assert drifted.confidence < normal.confidence * 0.5
