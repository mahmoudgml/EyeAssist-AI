"""Jaw-free posture drift detector, blink/closure detector, and confidence estimator."""

from __future__ import annotations

import math

from .feature_engineering import ExtractedFeatures
from .models import CalibrationProfile, GazeTrackerConfig, RawFaceFeatures


def _clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, val))


def is_blinking(
    raw: RawFaceFeatures,
    features: ExtractedFeatures,
    config: GazeTrackerConfig,
    *,
    prev_max_blink: float | None = None,
    open_aspect_baseline: float | None = None,
) -> bool:
    """Return True if static closure, rapid blink onset, or sharp eye-height drop is detected."""
    max_blink = max(raw.eye_blink_left, raw.eye_blink_right)
    min_aspect = min(features.eye1_aspect_ratio, features.eye2_aspect_ratio)

    if max_blink >= config.blink_threshold or min_aspect < config.min_eye_aspect_ratio:
        return True

    if prev_max_blink is not None:
        blink_delta = max_blink - prev_max_blink
        if (
            blink_delta >= config.blink_onset_delta
            and max_blink >= config.blink_onset_min_level
        ):
            return True

    return (
        open_aspect_baseline is not None
        and min_aspect < open_aspect_baseline * config.blink_aspect_drop_ratio
    )


def is_blink_cleared(
    raw: RawFaceFeatures,
    features: ExtractedFeatures,
    config: GazeTrackerConfig,
    *,
    prev_max_blink: float | None = None,
    open_aspect_baseline: float | None = None,
    open_blink_baseline: float | None = None,
    prev_bino_v: float | None = None,
) -> bool:
    """Return True only when eyes have reliably reopened and iris vertical motion stabilized."""
    max_blink = max(raw.eye_blink_left, raw.eye_blink_right)
    min_aspect = min(features.eye1_aspect_ratio, features.eye2_aspect_ratio)

    exit_blink_cap = config.blink_exit_threshold
    if open_blink_baseline is not None:
        exit_blink_cap = min(exit_blink_cap, open_blink_baseline + 0.08)

    if max_blink >= exit_blink_cap:
        return False
    if min_aspect < config.min_eye_aspect_ratio:
        return False
    if (
        open_aspect_baseline is not None
        and min_aspect < open_aspect_baseline * config.blink_aspect_exit_ratio
    ):
        return False
    if prev_max_blink is not None:
        blink_delta = max_blink - prev_max_blink
        if (
            blink_delta >= config.blink_onset_delta
            and max_blink >= config.blink_onset_min_level
        ):
            return False
    return not (
        prev_bino_v is not None
        and abs(features.vector[1] - prev_bino_v) > config.blink_recovery_max_v_delta
    )


def compute_posture_drift(
    raw: RawFaceFeatures,
    features: ExtractedFeatures,
    profile: CalibrationProfile,
    config: GazeTrackerConfig,
) -> tuple[float, str | None]:
    """Compute jaw-free upper-cranium posture drift ratio relative to calibration.

    Returns (drift_ratio, reason). `drift_ratio >= 1.0` indicates the user has
    moved outside the calibrated seating/mounting envelope.
    Intentionally excludes jaw-coupled `head_pitch` so talking never triggers false drift.
    """
    pos_limit = max(config.max_face_position_drift, 1e-3)
    scale_limit = max(config.max_distance_scale_drift, 1e-3)
    angle_limit = max(config.max_head_pose_drift_rad, 1e-3)

    dx_ratio = abs(features.face_center_x - profile.neutral_face_center_x) / pos_limit
    dy_ratio = abs(features.face_center_y - profile.neutral_face_center_y) / pos_limit
    iod_rel = abs(features.inter_ocular_dist - profile.neutral_inter_ocular) / max(
        profile.neutral_inter_ocular, 1e-3
    )
    scale_ratio = iod_rel / scale_limit
    angle_diff = math.hypot(
        raw.head_yaw - profile.neutral_head_yaw,
        features.upper_face_roll - profile.neutral_head_roll,
    )
    angle_ratio = angle_diff / angle_limit

    max_ratio = max(dx_ratio, dy_ratio, scale_ratio, angle_ratio)
    if max_ratio < 1.0:
        return max_ratio, None

    if scale_ratio == max_ratio:
        reason = "Camera distance changed significantly — return to calibrated distance or press C to recalibrate."
    elif dx_ratio >= dy_ratio and dx_ratio == max_ratio:
        reason = "Head shifted horizontally from calibrated zone — center yourself or press C to recalibrate."
    elif dy_ratio == max_ratio:
        reason = "Head height shifted from calibrated zone — return to calibrated posture or press C to recalibrate."
    else:
        reason = "Head angle rotated outside calibrated zone — face screen or press C to recalibrate."
    return max_ratio, reason


def estimate_confidence(
    raw: RawFaceFeatures,
    features: ExtractedFeatures,
    profile: CalibrationProfile | None,
    config: GazeTrackerConfig,
) -> float:
    """Compute a deterministic tracking confidence score in [0.0, 1.0]."""
    if not raw.face_detected:
        return 0.0

    min_w = min(features.eye1_width, features.eye2_width)
    if min_w < config.min_eye_width:
        return 0.0

    visibility_score = _clamp(min_w / (2.5 * config.min_eye_width))

    max_blink = max(raw.eye_blink_left, raw.eye_blink_right)
    openness_score = _clamp(1.0 - (max_blink / max(config.blink_threshold, 1e-3)) * 0.65)

    disagreement = math.hypot(features.eye_h_disagreement, features.eye_v_disagreement)
    consistency_score = _clamp(1.0 - max(0.0, disagreement - 0.12) / 0.35)

    if profile is None:
        return _clamp(0.4 * visibility_score * openness_score * consistency_score)

    drift_ratio, _ = compute_posture_drift(raw, features, profile, config)
    # 1.0 inside inner 35% of tolerance zone, smoothly decaying toward 0.30 at boundary
    posture_score = _clamp(1.0 - max(0.0, drift_ratio - 0.35) / 0.95)

    cal_score = _clamp(1.0 - profile.cv_mean_error * 2.0, 0.35, 1.0)

    composite = (
        0.20 * visibility_score
        + 0.25 * openness_score
        + 0.15 * consistency_score
        + 0.30 * posture_score
        + 0.10 * cal_score
    )
    gate = min(visibility_score, posture_score)
    return _clamp(composite * (0.35 + 0.65 * gate))
