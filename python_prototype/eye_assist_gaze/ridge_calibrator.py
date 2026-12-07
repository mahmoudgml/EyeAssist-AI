"""Personalized v2 calibration: scale-floored standardization & differential Ridge penalties."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .feature_engineering import FEATURE_DIM, extract_features
from .models import (
    CURRENT_PROFILE_VERSION,
    CalibrationProfile,
    CalibrationReport,
    RawFaceFeatures,
)

DEFAULT_LAMBDA_GRID: tuple[float, ...] = (0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0)

# Physical minimum standard-deviation floors prevent stationary-head calibration
# from dividing tiny millimeter noise by ~0.001 and blowing up slopes.
FEATURE_MIN_STD: tuple[float, ...] = (
    0.010,  # 0: bino_u
    0.008,  # 1: bino_v
    0.025,  # 2: bino_bs_h
    0.025,  # 3: bino_bs_v
    0.250,  # 4: head_yaw (~14.3 deg physical scale floor)
    0.250,  # 5: upper_face_roll (~14.3 deg physical scale floor)
)

# Differential L2 penalty multipliers:
# Cross-axis eye terms get 4x penalty to suppress cross-axis jitter leakage;
# head terms get 12x penalty; head_yaw gets 1000x on Y to block yaw->Y coupling.
PENALTY_MULTIPLIERS_X: tuple[float, ...] = (
    1.0, 4.0, 1.0, 4.0, 12.0, 12.0,
)
PENALTY_MULTIPLIERS_Y: tuple[float, ...] = (
    4.0, 1.0, 4.0, 1.0, 1000.0, 12.0,
)


@dataclass(frozen=True)
class CalibrationSample:
    """Single calibration observation tied to a known normalized target."""

    target_id: int
    target_x: float
    target_y: float
    features: list[float]
    face_center_x: float
    face_center_y: float
    head_yaw: float
    upper_face_roll: float
    inter_ocular_dist: float


def _filter_target_outliers_mad(
    samples: Sequence[CalibrationSample],
    mad_multiplier: float = 2.5,
) -> list[CalibrationSample]:
    """Reject blink/saccade outliers per calibration target using MAD on mean iris ratios."""
    if len(samples) <= 3:
        return list(samples)

    pts = np.array([[s.features[0], s.features[1]] for s in samples], dtype=np.float64)
    median_pt = np.median(pts, axis=0)
    dists = np.linalg.norm(pts - median_pt, axis=1)
    med_dist = float(np.median(dists))
    mad = float(np.median(np.abs(dists - med_dist)))

    if mad < 1e-6:
        return list(samples)

    threshold = med_dist + mad_multiplier * (1.4826 * mad)
    kept = [s for s, d in zip(samples, dists) if float(d) <= threshold]
    if len(kept) < 3:
        order = np.argsort(dists)[:3]
        return [samples[int(i)] for i in order]
    return kept


def _solve_weighted_ridge_unpenalized_intercept(
    x_std: np.ndarray,
    y: np.ndarray,
    reg_lambda: float,
    penalty_multipliers: Sequence[float],
) -> np.ndarray:
    """Solve (X_aug^T X_aug + lambda * diag(0, m_0..m_{d-1})) w = X_aug^T y."""
    n, d = x_std.shape
    x_aug = np.ones((n, d + 1), dtype=np.float64)
    x_aug[:, 1:] = x_std

    a = x_aug.T @ x_aug
    a[0, 0] += 1e-9
    for i in range(d):
        a[i + 1, i + 1] += reg_lambda * penalty_multipliers[i]

    b = x_aug.T @ y
    return np.linalg.solve(a, b)


def _standardize(
    x: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    return (x - mean) / std


def _compute_standardizer(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(x, axis=0)
    raw_std = np.std(x, axis=0)
    min_std = np.array(FEATURE_MIN_STD, dtype=np.float64)
    std = np.maximum(raw_std, min_std)
    return mean, std


def predict_from_profile(profile: CalibrationProfile, features: Sequence[float]) -> tuple[float, float]:
    """Predict normalized (x, y) screen coordinates from a fitted CalibrationProfile."""
    if len(features) != FEATURE_DIM:
        raise ValueError(f"Expected {FEATURE_DIM} features, got {len(features)}")

    pred_x = profile.weights_x[0]
    pred_y = profile.weights_y[0]
    for i in range(FEATURE_DIM):
        z = (features[i] - profile.feature_mean[i]) / profile.feature_std[i]
        pred_x += profile.weights_x[i + 1] * z
        pred_y += profile.weights_y[i + 1] * z
    return pred_x, pred_y


class RidgeCalibrator:
    """Collects per-target calibration frames and fits a regularized v2 gaze mapper."""

    def __init__(
        self,
        lambda_grid: Sequence[float] = DEFAULT_LAMBDA_GRID,
        acceptable_cv_error: float = 0.14,
    ) -> None:
        self.lambda_grid = tuple(float(v) for v in lambda_grid)
        self.acceptable_cv_error = float(acceptable_cv_error)
        self._target_groups: dict[int, list[CalibrationSample]] = {}
        self._next_target_id = 0

    def reset(self) -> None:
        self._target_groups.clear()
        self._next_target_id = 0

    def add_target_frames(
        self,
        target_x: float,
        target_y: float,
        raw_frames: Sequence[RawFaceFeatures],
        blink_threshold: float = 0.50,
        min_eye_width: float = 0.012,
        min_eye_aspect_ratio: float = 0.09,
    ) -> int:
        """Validate and add frames captured while user fixated on (target_x, target_y)."""
        target_id = self._next_target_id
        self._next_target_id += 1

        samples: list[CalibrationSample] = []
        for raw in raw_frames:
            if not raw.face_detected:
                continue
            if raw.eye_blink_left >= blink_threshold or raw.eye_blink_right >= blink_threshold:
                continue
            extracted = extract_features(raw)
            if extracted.eye1_width < min_eye_width or extracted.eye2_width < min_eye_width:
                continue
            if (
                extracted.eye1_aspect_ratio < min_eye_aspect_ratio
                or extracted.eye2_aspect_ratio < min_eye_aspect_ratio
            ):
                continue
            samples.append(
                CalibrationSample(
                    target_id=target_id,
                    target_x=float(target_x),
                    target_y=float(target_y),
                    features=extracted.vector,
                    face_center_x=extracted.face_center_x,
                    face_center_y=extracted.face_center_y,
                    head_yaw=raw.head_yaw,
                    upper_face_roll=extracted.upper_face_roll,
                    inter_ocular_dist=extracted.inter_ocular_dist,
                )
            )

        if samples:
            self._target_groups[target_id] = samples
        return len(samples)

    @property
    def target_count(self) -> int:
        return len(self._target_groups)

    def fit(self, metadata: dict | None = None) -> tuple[CalibrationProfile, CalibrationReport]:
        """Fit X and Y Ridge regressors using Leave-One-Target-Group-Out CV."""
        if len(self._target_groups) < 4:
            raise ValueError(
                f"At least 4 distinct calibration targets are required, got {len(self._target_groups)}."
            )

        filtered_groups: dict[int, list[CalibrationSample]] = {}
        all_samples: list[CalibrationSample] = []
        for tid, group in self._target_groups.items():
            cleaned = _filter_target_outliers_mad(group)
            filtered_groups[tid] = cleaned
            all_samples.extend(cleaned)

        x_all = np.array([s.features for s in all_samples], dtype=np.float64)
        yx_all = np.array([s.target_x for s in all_samples], dtype=np.float64)
        yy_all = np.array([s.target_y for s in all_samples], dtype=np.float64)
        group_ids = np.array([s.target_id for s in all_samples], dtype=np.int64)
        unique_groups = sorted(filtered_groups.keys())

        best_lambda_x, best_preds_x = self._select_lambda_logo_cv(
            x_all, yx_all, group_ids, unique_groups, PENALTY_MULTIPLIERS_X
        )
        best_lambda_y, best_preds_y = self._select_lambda_logo_cv(
            x_all, yy_all, group_ids, unique_groups, PENALTY_MULTIPLIERS_Y
        )

        err_x_list: list[float] = []
        err_y_list: list[float] = []
        euclid_list: list[float] = []
        for gid in unique_groups:
            mask = group_ids == gid
            dx = float(np.mean(best_preds_x[mask]) - np.mean(yx_all[mask]))
            dy = float(np.mean(best_preds_y[mask]) - np.mean(yy_all[mask]))
            err_x_list.append(abs(dx))
            err_y_list.append(abs(dy))
            euclid_list.append(math.hypot(dx, dy))

        mean_err_x = float(np.mean(err_x_list))
        mean_err_y = float(np.mean(err_y_list))
        mean_euclid = float(np.mean(euclid_list))

        mean, std = _compute_standardizer(x_all)
        x_std = _standardize(x_all, mean, std)
        weights_x = _solve_weighted_ridge_unpenalized_intercept(
            x_std, yx_all, best_lambda_x, PENALTY_MULTIPLIERS_X
        )
        weights_y = _solve_weighted_ridge_unpenalized_intercept(
            x_std, yy_all, best_lambda_y, PENALTY_MULTIPLIERS_Y
        )

        neutral_cx = float(np.median([s.face_center_x for s in all_samples]))
        neutral_cy = float(np.median([s.face_center_y for s in all_samples]))
        neutral_yaw = float(np.median([s.head_yaw for s in all_samples]))
        neutral_roll = float(np.median([s.upper_face_roll for s in all_samples]))
        neutral_iod = float(np.median([s.inter_ocular_dist for s in all_samples]))

        is_acceptable = mean_euclid <= self.acceptable_cv_error
        warning = None
        if not is_acceptable:
            warning = (
                f"Calibration CV error ({mean_euclid:.3f}) exceeded threshold "
                f"({self.acceptable_cv_error:.3f}). Consider recalibrating with steadier focus "
                f"and better frontal lighting."
            )

        profile = CalibrationProfile(
            version=CURRENT_PROFILE_VERSION,
            feature_mean=[float(v) for v in mean],
            feature_std=[float(v) for v in std],
            weights_x=[float(v) for v in weights_x],
            weights_y=[float(v) for v in weights_y],
            neutral_face_center_x=neutral_cx,
            neutral_face_center_y=neutral_cy,
            neutral_head_yaw=neutral_yaw,
            neutral_head_roll=neutral_roll,
            neutral_inter_ocular=neutral_iod,
            cv_mean_error=mean_euclid,
            lambda_x=best_lambda_x,
            lambda_y=best_lambda_y,
            metadata=dict(metadata or {}),
        )

        report = CalibrationReport(
            is_acceptable=is_acceptable,
            mean_normalized_error=mean_euclid,
            horizontal_error=mean_err_x,
            vertical_error=mean_err_y,
            valid_samples_used=len(all_samples),
            selected_lambda_x=best_lambda_x,
            selected_lambda_y=best_lambda_y,
            warning_message=warning,
        )
        return profile, report

    def _select_lambda_logo_cv(
        self,
        x_all: np.ndarray,
        y_all: np.ndarray,
        group_ids: np.ndarray,
        unique_groups: Sequence[int],
        penalty_multipliers: Sequence[float],
    ) -> tuple[float, np.ndarray]:
        """Select optimal L2 penalty via Leave-One-Target-Group-Out Cross-Validation."""
        best_lambda = self.lambda_grid[0]
        best_mse = float("inf")
        best_preds = np.zeros_like(y_all)

        for lam in self.lambda_grid:
            oof_preds = np.zeros_like(y_all)
            for gid in unique_groups:
                val_mask = group_ids == gid
                train_mask = ~val_mask

                x_train, y_train = x_all[train_mask], y_all[train_mask]
                x_val = x_all[val_mask]

                mean, std = _compute_standardizer(x_train)
                x_train_std = _standardize(x_train, mean, std)
                x_val_std = _standardize(x_val, mean, std)

                w = _solve_weighted_ridge_unpenalized_intercept(
                    x_train_std, y_train, lam, penalty_multipliers
                )
                x_val_aug = np.ones((x_val_std.shape[0], x_val_std.shape[1] + 1), dtype=np.float64)
                x_val_aug[:, 1:] = x_val_std
                oof_preds[val_mask] = x_val_aug @ w

            mse = float(np.mean((oof_preds - y_all) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_lambda = lam
                best_preds = oof_preds

        return best_lambda, best_preds
