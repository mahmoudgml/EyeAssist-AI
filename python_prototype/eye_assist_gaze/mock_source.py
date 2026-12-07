"""Synthetic & replayable face-feature generator for offline testing & parity vectors."""

from __future__ import annotations

import math
import random

from .models import RawFaceFeatures


def _rotate_2d(
    px: float,
    py: float,
    cx: float,
    cy: float,
    angle_rad: float,
) -> tuple[float, float]:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    dx = px - cx
    dy = py - cy
    return cx + c * dx - s * dy, cy + s * dx + c * dy


def generate_synthetic_face_features(
    true_x: float,
    true_y: float,
    timestamp_ms: int,
    *,
    head_yaw: float = 0.0,
    head_pitch: float = 0.0,
    head_roll: float = 0.0,
    face_shift_x: float = 0.0,
    face_shift_y: float = 0.0,
    distance_scale: float = 1.0,
    eye_opening_scale: float = 1.0,
    blink_left: float = 0.04,
    blink_right: float = 0.04,
    noise_std: float = 0.0,
    rng: random.Random | None = None,
) -> RawFaceFeatures:
    """Create a physically plausible synthetic RawFaceFeatures packet for a known screen gaze.

    Supports rigid 2D head roll, 2D camera translation (face_shift_x/y),
    camera distance scaling (distance_scale), squinting (eye_opening_scale),
    and jaw-induced head_pitch perturbations.
    """
    r = rng or random.Random(0)

    def jitter() -> float:
        return r.gauss(0.0, noise_std) if noise_std > 0.0 else 0.0

    eye_w = 0.08 * distance_scale
    open_factor = max(0.02, eye_opening_scale * (1.0 - 0.85 * max(blink_left, blink_right)))
    eye_h = 0.028 * distance_scale * open_factor

    cx = 0.50 + face_shift_x + 0.06 * head_yaw
    cy = 0.45 + face_shift_y

    # Unrotated eye box anchors around face center (cx, cy)
    e1_outer_x, e1_outer_y = cx - 0.12 * distance_scale, cy
    e1_inner_x, e1_inner_y = e1_outer_x + eye_w, cy
    e2_inner_x, e2_inner_y = cx + 0.04 * distance_scale, cy
    e2_outer_x, e2_outer_y = e2_inner_x + eye_w, cy

    # Eye-in-head iris displacement (counter-rotates mildly for head_yaw)
    h_ratio = 0.28 + 0.44 * true_x - 0.12 * head_yaw
    v_ratio = -0.09 + 0.18 * true_y

    e1_iris_x = e1_outer_x + (h_ratio + jitter()) * eye_w
    e1_iris_y = cy + (v_ratio + jitter()) * eye_w
    e2_iris_x = e2_inner_x + (h_ratio + jitter()) * eye_w
    e2_iris_y = cy + (v_ratio + jitter()) * eye_w

    e1_upper_x, e1_upper_y = 0.5 * (e1_outer_x + e1_inner_x), cy - 0.5 * eye_h
    e1_lower_x, e1_lower_y = 0.5 * (e1_outer_x + e1_inner_x), cy + 0.5 * eye_h
    e2_upper_x, e2_upper_y = 0.5 * (e2_inner_x + e2_outer_x), cy - 0.5 * eye_h
    e2_lower_x, e2_lower_y = 0.5 * (e2_inner_x + e2_outer_x), cy + 0.5 * eye_h

    # Apply rigid 2D head tilt (roll) around face center (cx, cy)
    if abs(head_roll) > 1e-9:
        e1_outer_x, e1_outer_y = _rotate_2d(e1_outer_x, e1_outer_y, cx, cy, head_roll)
        e1_inner_x, e1_inner_y = _rotate_2d(e1_inner_x, e1_inner_y, cx, cy, head_roll)
        e1_upper_x, e1_upper_y = _rotate_2d(e1_upper_x, e1_upper_y, cx, cy, head_roll)
        e1_lower_x, e1_lower_y = _rotate_2d(e1_lower_x, e1_lower_y, cx, cy, head_roll)
        e1_iris_x, e1_iris_y = _rotate_2d(e1_iris_x, e1_iris_y, cx, cy, head_roll)

        e2_inner_x, e2_inner_y = _rotate_2d(e2_inner_x, e2_inner_y, cx, cy, head_roll)
        e2_outer_x, e2_outer_y = _rotate_2d(e2_outer_x, e2_outer_y, cx, cy, head_roll)
        e2_upper_x, e2_upper_y = _rotate_2d(e2_upper_x, e2_upper_y, cx, cy, head_roll)
        e2_lower_x, e2_lower_y = _rotate_2d(e2_lower_x, e2_lower_y, cx, cy, head_roll)
        e2_iris_x, e2_iris_y = _rotate_2d(e2_iris_x, e2_iris_y, cx, cy, head_roll)

    gaze_h = (true_x - 0.5) * 2.0
    gaze_v = (true_y - 0.5) * 2.0

    look_out_left = max(0.0, gaze_h * 0.70)
    look_in_left = max(0.0, -gaze_h * 0.70)
    look_in_right = max(0.0, gaze_h * 0.70)
    look_out_right = max(0.0, -gaze_h * 0.70)
    look_down = max(0.0, gaze_v * 0.65)
    look_up = max(0.0, -gaze_v * 0.65)

    return RawFaceFeatures(
        timestamp_ms=timestamp_ms,
        face_detected=True,
        eye1_outer_x=e1_outer_x,
        eye1_outer_y=e1_outer_y,
        eye1_inner_x=e1_inner_x,
        eye1_inner_y=e1_inner_y,
        eye1_upper_x=e1_upper_x,
        eye1_upper_y=e1_upper_y,
        eye1_lower_x=e1_lower_x,
        eye1_lower_y=e1_lower_y,
        eye1_iris_x=e1_iris_x,
        eye1_iris_y=e1_iris_y,
        eye2_inner_x=e2_inner_x,
        eye2_inner_y=e2_inner_y,
        eye2_outer_x=e2_outer_x,
        eye2_outer_y=e2_outer_y,
        eye2_upper_x=e2_upper_x,
        eye2_upper_y=e2_upper_y,
        eye2_lower_x=e2_lower_x,
        eye2_lower_y=e2_lower_y,
        eye2_iris_x=e2_iris_x,
        eye2_iris_y=e2_iris_y,
        eye_blink_left=blink_left,
        eye_blink_right=blink_right,
        eye_look_in_left=look_in_left,
        eye_look_out_left=look_out_left,
        eye_look_up_left=look_up,
        eye_look_down_left=look_down,
        eye_look_in_right=look_in_right,
        eye_look_out_right=look_out_right,
        eye_look_up_right=look_up,
        eye_look_down_right=look_down,
        head_yaw=head_yaw,
        head_pitch=head_pitch,
        head_roll=head_roll,
    )


def standard_calibration_grid(
    points: int = 9,
    *,
    include_center_tolerance: bool = False,
) -> list[tuple[float, float]]:
    """Return interleaved (non-monotonic) normalized calibration target coordinates.

    Interleaving top, bottom, and middle targets breaks any spurious correlation
    between slow posture settling over time and vertical screen coordinate Y.
    `include_center_tolerance` optionally appends a final center point (0.50, 0.50)
    without requiring any deliberate head motion.
    """
    if points == 5:
        grid = [
            (0.50, 0.50),
            (0.10, 0.12),
            (0.90, 0.88),
            (0.90, 0.12),
            (0.10, 0.88),
        ]
    elif points == 9:
        grid = [
            (0.50, 0.50),  # 1: Center
            (0.10, 0.12),  # 2: Top-left
            (0.90, 0.88),  # 3: Bottom-right
            (0.90, 0.12),  # 4: Top-right
            (0.10, 0.88),  # 5: Bottom-left
            (0.50, 0.12),  # 6: Top-center
            (0.50, 0.88),  # 7: Bottom-center
            (0.10, 0.50),  # 8: Middle-left
            (0.90, 0.50),  # 9: Middle-right
        ]
    else:
        raise ValueError("Supported calibration grids are 5 or 9 points.")

    if include_center_tolerance:
        grid.append((0.50, 0.50))
    return grid


def evaluate_unseen_grid_points() -> list[tuple[float, float]]:
    """Return 12 unseen verification points distinct from the 9-point calibration grid."""
    xs = (0.20, 0.40, 0.60, 0.80)
    ys = (0.22, 0.50, 0.78)
    return [(x, y) for y in ys for x in xs]
