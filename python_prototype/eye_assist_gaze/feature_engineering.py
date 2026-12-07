"""Binocular-fused, roll/translation/zoom/jaw/squint-invariant feature extraction (v3)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .models import RawFaceFeatures

FEATURE_DIM = 6
_EPS = 1e-6


@dataclass(frozen=True)
class ExtractedFeatures:
    """Engineered 6-dim binocular eye-gaze feature vector plus upper-cranium diagnostics."""

    vector: list[float]
    eye1_width: float
    eye2_width: float
    eye1_aspect_ratio: float
    eye2_aspect_ratio: float
    face_center_x: float
    face_center_y: float
    upper_face_roll: float
    inter_ocular_dist: float
    eye_h_disagreement: float
    eye_v_disagreement: float


def extract_euler_from_matrix4x4(matrix_flat: list[float]) -> tuple[float, float, float]:
    """Extract (yaw, pitch, roll) in radians from a row-major 4x4 transformation matrix."""
    if len(matrix_flat) != 16:
        return 0.0, 0.0, 0.0

    r00, _r01, _r02 = matrix_flat[0], matrix_flat[1], matrix_flat[2]
    r10, r11, r12 = matrix_flat[4], matrix_flat[5], matrix_flat[6]
    r20, r21, r22 = matrix_flat[8], matrix_flat[9], matrix_flat[10]

    sy = math.sqrt(r00 * r00 + r10 * r10)
    if sy > 1e-6:
        pitch = math.atan2(r21, r22)
        yaw = math.atan2(-r20, sy)
        roll = math.atan2(r10, r00)
    else:
        pitch = math.atan2(-r12, r11)
        yaw = math.atan2(-r20, sy)
        roll = 0.0

    return yaw, pitch, roll


def extract_features(raw: RawFaceFeatures) -> ExtractedFeatures:
    """Transform RawFaceFeatures into the 6-dimensional v3 binocular vector.

    Fuses left and right eye ratios & blendshapes using visibility/openness weights
    prior to Ridge regression, making opposite-sign left/right weight cancellation
    (which amplified independent per-eye iris jitter by 2.8x in v2) impossible.
    """
    # Eye 1 local basis: outer (33) -> inner (133)
    dx1 = raw.eye1_inner_x - raw.eye1_outer_x
    dy1 = raw.eye1_inner_y - raw.eye1_outer_y
    eye1_width = math.hypot(dx1, dy1)
    safe_w1 = max(eye1_width, _EPS)
    ux1, uy1 = dx1 / safe_w1, dy1 / safe_w1
    vx1, vy1 = -uy1, ux1

    # Eye 2 local basis: inner (362) -> outer (263)
    dx2 = raw.eye2_outer_x - raw.eye2_inner_x
    dy2 = raw.eye2_outer_y - raw.eye2_inner_y
    eye2_width = math.hypot(dx2, dy2)
    safe_w2 = max(eye2_width, _EPS)
    ux2, uy2 = dx2 / safe_w2, dy2 / safe_w2
    vx2, vy2 = -uy2, ux2

    # Eye opening heights (used ONLY for blink/closure quality gating, NOT regression)
    eye1_height = math.hypot(
        raw.eye1_lower_x - raw.eye1_upper_x,
        raw.eye1_lower_y - raw.eye1_upper_y,
    )
    eye2_height = math.hypot(
        raw.eye2_lower_x - raw.eye2_upper_x,
        raw.eye2_lower_y - raw.eye2_upper_y,
    )

    eye1_mid_x = 0.5 * (raw.eye1_outer_x + raw.eye1_inner_x)
    eye1_mid_y = 0.5 * (raw.eye1_outer_y + raw.eye1_inner_y)
    eye2_mid_x = 0.5 * (raw.eye2_inner_x + raw.eye2_outer_x)
    eye2_mid_y = 0.5 * (raw.eye2_inner_y + raw.eye2_outer_y)

    eye1_u = ((raw.eye1_iris_x - raw.eye1_outer_x) * ux1 + (raw.eye1_iris_y - raw.eye1_outer_y) * uy1) / safe_w1
    eye1_v = ((raw.eye1_iris_x - eye1_mid_x) * vx1 + (raw.eye1_iris_y - eye1_mid_y) * vy1) / safe_w1

    eye2_u = ((raw.eye2_iris_x - raw.eye2_inner_x) * ux2 + (raw.eye2_iris_y - raw.eye2_inner_y) * uy2) / safe_w2
    eye2_v = ((raw.eye2_iris_x - eye2_mid_x) * vx2 + (raw.eye2_iris_y - eye2_mid_y) * vy2) / safe_w2

    bs_left_h = raw.eye_look_out_left - raw.eye_look_in_left
    bs_left_v = raw.eye_look_down_left - raw.eye_look_up_left
    bs_right_h = raw.eye_look_in_right - raw.eye_look_out_right
    bs_right_v = raw.eye_look_down_right - raw.eye_look_up_right

    # Visibility & openness-weighted binocular fusion (equal 50/50 when symmetric)
    q1 = safe_w1 * max(0.20, 1.0 - max(0.0, min(1.0, raw.eye_blink_left)))
    q2 = safe_w2 * max(0.20, 1.0 - max(0.0, min(1.0, raw.eye_blink_right)))
    q_sum = max(q1 + q2, _EPS)

    bino_u = (q1 * eye1_u + q2 * eye2_u) / q_sum
    bino_v = (q1 * eye1_v + q2 * eye2_v) / q_sum
    bino_bs_h = (q1 * bs_left_h + q2 * bs_right_h) / q_sum
    bino_bs_v = (q1 * bs_left_v + q2 * bs_right_v) / q_sum

    face_center_x = 0.5 * (raw.eye1_outer_x + raw.eye2_outer_x)
    face_center_y = 0.5 * (raw.eye1_outer_y + raw.eye2_outer_y)
    outer_dx = raw.eye2_outer_x - raw.eye1_outer_x
    outer_dy = raw.eye2_outer_y - raw.eye1_outer_y
    inter_ocular_dist = math.hypot(outer_dx, outer_dy)
    upper_face_roll = math.atan2(outer_dy, max(outer_dx, _EPS))

    vector = [
        bino_u,
        bino_v,
        bino_bs_h,
        bino_bs_v,
        raw.head_yaw,
        upper_face_roll,
    ]

    return ExtractedFeatures(
        vector=vector,
        eye1_width=eye1_width,
        eye2_width=eye2_width,
        eye1_aspect_ratio=eye1_height / safe_w1,
        eye2_aspect_ratio=eye2_height / safe_w2,
        face_center_x=face_center_x,
        face_center_y=face_center_y,
        upper_face_roll=upper_face_roll,
        inter_ocular_dist=inter_ocular_dist,
        eye_h_disagreement=abs(eye1_u - eye2_u),
        eye_v_disagreement=abs(eye1_v - eye2_v),
    )
