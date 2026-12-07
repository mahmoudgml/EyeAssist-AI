"""EyeAssist Phase 1 Eye-Gaze Tracking Python Engine (v2)."""

from .confidence import (
    compute_posture_drift,
    estimate_confidence,
    is_blink_cleared,
    is_blinking,
)
from .engine import GazeEngine
from .evaluation import (
    EvaluationSummary,
    TargetObservation,
    compute_evaluation_summary,
    percentile,
)
from .feature_engineering import (
    FEATURE_DIM,
    ExtractedFeatures,
    extract_euler_from_matrix4x4,
    extract_features,
)
from .models import (
    CURRENT_PROFILE_VERSION,
    CalibrationProfile,
    CalibrationReport,
    GazePoint,
    GazeTrackerConfig,
    RawFaceFeatures,
    TrackingState,
)
from .one_euro_filter import OneEuroFilter1D, OneEuroFilter2D
from .ridge_calibrator import RidgeCalibrator, predict_from_profile

__all__ = [
    "CURRENT_PROFILE_VERSION",
    "FEATURE_DIM",
    "CalibrationProfile",
    "CalibrationReport",
    "EvaluationSummary",
    "ExtractedFeatures",
    "GazeEngine",
    "GazePoint",
    "GazeTrackerConfig",
    "OneEuroFilter1D",
    "OneEuroFilter2D",
    "RawFaceFeatures",
    "RidgeCalibrator",
    "TargetObservation",
    "TrackingState",
    "compute_evaluation_summary",
    "compute_posture_drift",
    "estimate_confidence",
    "extract_euler_from_matrix4x4",
    "extract_features",
    "is_blink_cleared",
    "is_blinking",
    "percentile",
    "predict_from_profile",
]
