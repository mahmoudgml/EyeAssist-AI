"""Unit tests for feature extraction and head-pose matrix decomposition."""

import math

from eye_assist_gaze.feature_engineering import (
    FEATURE_DIM,
    extract_euler_from_matrix4x4,
    extract_features,
)
from eye_assist_gaze.mock_source import generate_synthetic_face_features


def test_feature_vector_has_expected_dimension_and_values() -> None:
    raw = generate_synthetic_face_features(0.5, 0.5, timestamp_ms=1000)
    feats = extract_features(raw)

    assert len(feats.vector) == FEATURE_DIM
    # Center gaze -> binocular iris horizontal ratio near 0.5, vertical ratio near 0.0
    assert math.isclose(feats.vector[0], 0.5, abs_tol=1e-6)
    assert math.isclose(feats.vector[1], 0.0, abs_tol=1e-6)
    assert feats.eye1_width > 0.05
    assert feats.eye2_width > 0.05


def test_vertical_ratio_invariant_to_partial_squint() -> None:
    """Normalizing vertical iris offset by eye WIDTH keeps vertical ratio stable during squint."""
    open_eye = generate_synthetic_face_features(0.5, 0.7, timestamp_ms=1000, blink_left=0.0, blink_right=0.0)
    squinting = generate_synthetic_face_features(0.5, 0.7, timestamp_ms=1033, blink_left=0.45, blink_right=0.45)

    f_open = extract_features(open_eye)
    f_squint = extract_features(squinting)

    assert math.isclose(f_open.vector[1], f_squint.vector[1], abs_tol=1e-6)
    assert f_squint.eye1_aspect_ratio < f_open.eye1_aspect_ratio


def test_euler_identity_matrix_returns_zeros() -> None:
    identity = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
    yaw, pitch, roll = extract_euler_from_matrix4x4(identity)
    assert math.isclose(yaw, 0.0, abs_tol=1e-9)
    assert math.isclose(pitch, 0.0, abs_tol=1e-9)
    assert math.isclose(roll, 0.0, abs_tol=1e-9)
