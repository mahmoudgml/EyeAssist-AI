"""Core data models for EyeAssist Eye-Gaze Tracking."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

CURRENT_PROFILE_VERSION = 3
EXPECTED_FEATURE_DIM = 6


class TrackingState(str, Enum):
    """Operational state of the eye-gaze tracker."""

    UNINITIALIZED = "uninitialized"
    UNCALIBRATED = "uncalibrated"
    TRACKING = "tracking"
    BLINKING = "blinking"
    POSTURE_DRIFT = "posture_drift"
    NO_FACE_DETECTED = "no_face_detected"
    LOW_LIGHT_OR_OCCLUDED = "low_light_or_occluded"
    ERROR = "error"


@dataclass(frozen=True)
class GazePoint:
    """Normalized screen gaze estimate matching EyeAssist's JSON contract."""

    x: float
    y: float
    confidence: float
    timestamp: int
    state: TrackingState = TrackingState.TRACKING

    def to_json_dict(self) -> dict[str, Any]:
        """Return the exact contract payload expected by Flutter/Backend."""
        return {
            "x": round(float(self.x), 6),
            "y": round(float(self.y), 6),
            "confidence": round(float(self.confidence), 6),
            "timestamp": int(self.timestamp),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_json_dict())


@dataclass(frozen=True)
class GazeTrackerConfig:
    """Configurable parameters for smoothing, blink gating, recovery, and drift."""

    target_fps: int = 30
    smoothing_min_cutoff: float = 0.45
    smoothing_beta: float = 0.35
    smoothing_d_cutoff: float = 1.0
    blink_threshold: float = 0.42
    blink_exit_threshold: float = 0.25
    blink_onset_delta: float = 0.10
    blink_onset_min_level: float = 0.26
    blink_aspect_drop_ratio: float = 0.58
    blink_aspect_exit_ratio: float = 0.85
    blink_recovery_frames: int = 2
    blink_recovery_min_ms: int = 15
    blink_recovery_max_v_delta: float = 0.015
    min_eye_aspect_ratio: float = 0.11
    max_blink_hold_ms: int = 350
    reentry_settle_frames: int = 3
    posture_drift_sustain_ms: int = 1500
    max_face_position_drift: float = 0.14
    max_distance_scale_drift: float = 0.28
    max_head_pose_drift_rad: float = 0.35
    min_eye_width: float = 0.012
    use_gpu_delegate: bool = True


@dataclass(frozen=True)
class RawFaceFeatures:
    """Compact per-frame facial/eye feature packet produced by MediaPipe.

    Uses identical MediaPipe Face Landmarker (478-point) indices across
    Python, Android (Kotlin), and iOS (Swift):
      - Eye 1 (viewer-left / subject-right): outer=33, inner=133, upper=159, lower=145, iris=468
      - Eye 2 (viewer-right / subject-left): inner=362, outer=263, upper=386, lower=374, iris=473
    """

    timestamp_ms: int
    face_detected: bool = True

    # Eye 1 landmarks (normalized image coords [0..1])
    eye1_outer_x: float = 0.0
    eye1_outer_y: float = 0.0
    eye1_inner_x: float = 0.0
    eye1_inner_y: float = 0.0
    eye1_upper_x: float = 0.0
    eye1_upper_y: float = 0.0
    eye1_lower_x: float = 0.0
    eye1_lower_y: float = 0.0
    eye1_iris_x: float = 0.0
    eye1_iris_y: float = 0.0

    # Eye 2 landmarks (normalized image coords [0..1])
    eye2_inner_x: float = 0.0
    eye2_inner_y: float = 0.0
    eye2_outer_x: float = 0.0
    eye2_outer_y: float = 0.0
    eye2_upper_x: float = 0.0
    eye2_upper_y: float = 0.0
    eye2_lower_x: float = 0.0
    eye2_lower_y: float = 0.0
    eye2_iris_x: float = 0.0
    eye2_iris_y: float = 0.0

    # ARKit-compatible MediaPipe eye blendshapes [0..1]
    eye_blink_left: float = 0.0
    eye_blink_right: float = 0.0
    eye_look_in_left: float = 0.0
    eye_look_out_left: float = 0.0
    eye_look_up_left: float = 0.0
    eye_look_down_left: float = 0.0
    eye_look_in_right: float = 0.0
    eye_look_out_right: float = 0.0
    eye_look_up_right: float = 0.0
    eye_look_down_right: float = 0.0

    # 3D head pose Euler angles (radians) from 4x4 facialTransformationMatrix
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    head_roll: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestampMs": self.timestamp_ms,
            "faceDetected": self.face_detected,
            "eye1OuterX": self.eye1_outer_x,
            "eye1OuterY": self.eye1_outer_y,
            "eye1InnerX": self.eye1_inner_x,
            "eye1InnerY": self.eye1_inner_y,
            "eye1UpperX": self.eye1_upper_x,
            "eye1UpperY": self.eye1_upper_y,
            "eye1LowerX": self.eye1_lower_x,
            "eye1LowerY": self.eye1_lower_y,
            "eye1IrisX": self.eye1_iris_x,
            "eye1IrisY": self.eye1_iris_y,
            "eye2InnerX": self.eye2_inner_x,
            "eye2InnerY": self.eye2_inner_y,
            "eye2OuterX": self.eye2_outer_x,
            "eye2OuterY": self.eye2_outer_y,
            "eye2UpperX": self.eye2_upper_x,
            "eye2UpperY": self.eye2_upper_y,
            "eye2LowerX": self.eye2_lower_x,
            "eye2LowerY": self.eye2_lower_y,
            "eye2IrisX": self.eye2_iris_x,
            "eye2IrisY": self.eye2_iris_y,
            "eyeBlinkLeft": self.eye_blink_left,
            "eyeBlinkRight": self.eye_blink_right,
            "eyeLookInLeft": self.eye_look_in_left,
            "eyeLookOutLeft": self.eye_look_out_left,
            "eyeLookUpLeft": self.eye_look_up_left,
            "eyeLookDownLeft": self.eye_look_down_left,
            "eyeLookInRight": self.eye_look_in_right,
            "eyeLookOutRight": self.eye_look_out_right,
            "eyeLookUpRight": self.eye_look_up_right,
            "eyeLookDownRight": self.eye_look_down_right,
            "headYaw": self.head_yaw,
            "headPitch": self.head_pitch,
            "headRoll": self.head_roll,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RawFaceFeatures:
        return cls(
            timestamp_ms=int(data["timestampMs"]),
            face_detected=bool(data.get("faceDetected", True)),
            eye1_outer_x=float(data.get("eye1OuterX", 0.0)),
            eye1_outer_y=float(data.get("eye1OuterY", 0.0)),
            eye1_inner_x=float(data.get("eye1InnerX", 0.0)),
            eye1_inner_y=float(data.get("eye1InnerY", 0.0)),
            eye1_upper_x=float(data.get("eye1UpperX", 0.0)),
            eye1_upper_y=float(data.get("eye1UpperY", 0.0)),
            eye1_lower_x=float(data.get("eye1LowerX", 0.0)),
            eye1_lower_y=float(data.get("eye1LowerY", 0.0)),
            eye1_iris_x=float(data.get("eye1IrisX", 0.0)),
            eye1_iris_y=float(data.get("eye1IrisY", 0.0)),
            eye2_inner_x=float(data.get("eye2InnerX", 0.0)),
            eye2_inner_y=float(data.get("eye2InnerY", 0.0)),
            eye2_outer_x=float(data.get("eye2OuterX", 0.0)),
            eye2_outer_y=float(data.get("eye2OuterY", 0.0)),
            eye2_upper_x=float(data.get("eye2UpperX", 0.0)),
            eye2_upper_y=float(data.get("eye2UpperY", 0.0)),
            eye2_lower_x=float(data.get("eye2LowerX", 0.0)),
            eye2_lower_y=float(data.get("eye2LowerY", 0.0)),
            eye2_iris_x=float(data.get("eye2IrisX", 0.0)),
            eye2_iris_y=float(data.get("eye2IrisY", 0.0)),
            eye_blink_left=float(data.get("eyeBlinkLeft", 0.0)),
            eye_blink_right=float(data.get("eyeBlinkRight", 0.0)),
            eye_look_in_left=float(data.get("eyeLookInLeft", 0.0)),
            eye_look_out_left=float(data.get("eyeLookOutLeft", 0.0)),
            eye_look_up_left=float(data.get("eyeLookUpLeft", 0.0)),
            eye_look_down_left=float(data.get("eyeLookDownLeft", 0.0)),
            eye_look_in_right=float(data.get("eyeLookInRight", 0.0)),
            eye_look_out_right=float(data.get("eyeLookOutRight", 0.0)),
            eye_look_up_right=float(data.get("eyeLookUpRight", 0.0)),
            eye_look_down_right=float(data.get("eyeLookDownRight", 0.0)),
            head_yaw=float(data.get("headYaw", 0.0)),
            head_pitch=float(data.get("headPitch", 0.0)),
            head_roll=float(data.get("headRoll", 0.0)),
        )


@dataclass(frozen=True)
class CalibrationReport:
    """Quality summary produced after fitting a user's calibration model."""

    is_acceptable: bool
    mean_normalized_error: float
    horizontal_error: float
    vertical_error: float
    valid_samples_used: int
    selected_lambda_x: float
    selected_lambda_y: float
    warning_message: str | None = None


@dataclass
class CalibrationProfile:
    """Serializable per-patient Ridge Regression calibration weights (schema v2)."""

    version: int
    feature_mean: list[float]
    feature_std: list[float]
    weights_x: list[float]  # [intercept, w_0, ..., w_{d-1}]
    weights_y: list[float]  # [intercept, w_0, ..., w_{d-1}]
    neutral_face_center_x: float
    neutral_face_center_y: float
    neutral_head_yaw: float
    neutral_head_roll: float
    neutral_inter_ocular: float
    cv_mean_error: float
    lambda_x: float
    lambda_y: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "featureMean": self.feature_mean,
            "featureStd": self.feature_std,
            "weightsX": self.weights_x,
            "weightsY": self.weights_y,
            "neutralFaceCenterX": self.neutral_face_center_x,
            "neutralFaceCenterY": self.neutral_face_center_y,
            "neutralHeadYaw": self.neutral_head_yaw,
            "neutralHeadRoll": self.neutral_head_roll,
            "neutralInterOcular": self.neutral_inter_ocular,
            "cvMeanError": self.cv_mean_error,
            "lambdaX": self.lambda_x,
            "lambdaY": self.lambda_y,
            "metadata": self.metadata,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_json_dict())

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> CalibrationProfile:
        version = int(data.get("version", -1))
        if version != CURRENT_PROFILE_VERSION:
            raise ValueError(
                f"Incompatible calibration profile version {version} "
                f"(expected version {CURRENT_PROFILE_VERSION}). Please recalibrate."
            )
        feature_mean = [float(v) for v in data["featureMean"]]
        feature_std = [float(v) for v in data["featureStd"]]
        weights_x = [float(v) for v in data["weightsX"]]
        weights_y = [float(v) for v in data["weightsY"]]

        if (
            len(feature_mean) != EXPECTED_FEATURE_DIM
            or len(feature_std) != EXPECTED_FEATURE_DIM
            or len(weights_x) != EXPECTED_FEATURE_DIM + 1
            or len(weights_y) != EXPECTED_FEATURE_DIM + 1
        ):
            raise ValueError(
                f"Corrupted calibration profile dimensions (expected {EXPECTED_FEATURE_DIM} "
                f"features). Please recalibrate."
            )

        return cls(
            version=version,
            feature_mean=feature_mean,
            feature_std=feature_std,
            weights_x=weights_x,
            weights_y=weights_y,
            neutral_face_center_x=float(data["neutralFaceCenterX"]),
            neutral_face_center_y=float(data["neutralFaceCenterY"]),
            neutral_head_yaw=float(data["neutralHeadYaw"]),
            neutral_head_roll=float(data["neutralHeadRoll"]),
            neutral_inter_ocular=float(data["neutralInterOcular"]),
            cv_mean_error=float(data["cvMeanError"]),
            lambda_x=float(data["lambdaX"]),
            lambda_y=float(data["lambdaY"]),
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, raw: str) -> CalibrationProfile:
        return cls.from_json_dict(json.loads(raw))
