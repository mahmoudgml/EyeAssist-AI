"""Unified stateful GazeEngine (v3) shared identically with the Flutter Dart engine."""

from __future__ import annotations

from .confidence import (
    compute_posture_drift,
    estimate_confidence,
    is_blink_cleared,
    is_blinking,
)
from .feature_engineering import extract_features
from .models import (
    CalibrationProfile,
    GazePoint,
    GazeTrackerConfig,
    RawFaceFeatures,
    TrackingState,
)
from .one_euro_filter import OneEuroFilter2D
from .ridge_calibrator import predict_from_profile


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


class GazeEngine:
    """Transforms RawFaceFeatures into smoothed, calibrated, blink- & drift-guarded GazePoints."""

    def __init__(
        self,
        config: GazeTrackerConfig | None = None,
        profile: CalibrationProfile | None = None,
    ) -> None:
        self.config = config or GazeTrackerConfig()
        self._profile = profile
        self._filter = OneEuroFilter2D(
            min_cutoff=self.config.smoothing_min_cutoff,
            beta=self.config.smoothing_beta,
            d_cutoff=self.config.smoothing_d_cutoff,
        )
        self._last_valid_x = 0.5
        self._last_valid_y = 0.5
        self._pre_blink_anchor: tuple[float, float] | None = None
        self._prev_max_blink: float | None = None
        self._prev_bino_v: float | None = None
        self._open_aspect_baseline: float | None = None
        self._open_blink_baseline: float | None = None
        self._in_blink = False
        self._blink_start_ts: int | None = None
        self._blink_recovery_streak = 0
        self._blink_recovery_start_ts: int | None = None
        self._squint_escape_start_ts: int | None = None
        self._needs_reentry_settle = False
        self._reentry_valid_streak = 0
        self._drift_start_ts: int | None = None
        self._in_posture_drift = False
        self.last_drift_reason: str | None = None

    @property
    def profile(self) -> CalibrationProfile | None:
        return self._profile

    @property
    def is_calibrated(self) -> bool:
        return self._profile is not None

    def set_profile(self, profile: CalibrationProfile | None) -> None:
        self._profile = profile
        self.reset_filter()

    def reset_filter(self) -> None:
        self._filter.reset()
        self._pre_blink_anchor = None
        self._prev_max_blink = None
        self._prev_bino_v = None
        self._open_aspect_baseline = None
        self._open_blink_baseline = None
        self._in_blink = False
        self._blink_start_ts = None
        self._blink_recovery_streak = 0
        self._blink_recovery_start_ts = None
        self._squint_escape_start_ts = None
        self._needs_reentry_settle = False
        self._reentry_valid_streak = 0
        self._drift_start_ts = None
        self._in_posture_drift = False
        self.last_drift_reason = None

    def _on_tracking_interrupted(self) -> None:
        self._filter.reset()
        self._in_blink = False
        self._blink_start_ts = None
        self._blink_recovery_streak = 0
        self._blink_recovery_start_ts = None
        self._squint_escape_start_ts = None
        self._prev_max_blink = None
        self._prev_bino_v = None
        self._drift_start_ts = None
        if self.config.reentry_settle_frames > 1:
            self._needs_reentry_settle = True
            self._reentry_valid_streak = 0

    def process_frame(self, raw: RawFaceFeatures) -> GazePoint:
        """Process one compact face feature packet and produce a GazePoint."""
        ts = raw.timestamp_ms

        if not raw.face_detected:
            self._on_tracking_interrupted()
            return GazePoint(
                x=self._last_valid_x,
                y=self._last_valid_y,
                confidence=0.0,
                timestamp=ts,
                state=TrackingState.NO_FACE_DETECTED,
            )

        extracted = extract_features(raw)

        if min(extracted.eye1_width, extracted.eye2_width) < self.config.min_eye_width:
            self._on_tracking_interrupted()
            return GazePoint(
                x=self._last_valid_x,
                y=self._last_valid_y,
                confidence=0.0,
                timestamp=ts,
                state=TrackingState.LOW_LIGHT_OR_OCCLUDED,
            )

        max_blink = max(raw.eye_blink_left, raw.eye_blink_right)
        min_aspect = min(extracted.eye1_aspect_ratio, extracted.eye2_aspect_ratio)
        curr_bino_v = extracted.vector[1]
        prev_blink = self._prev_max_blink
        prev_bino_v = self._prev_bino_v
        self._prev_max_blink = max_blink
        self._prev_bino_v = curr_bino_v

        # Blink onset, full-closure hold, strict reopening hysteresis, and settling gate
        if not self._in_blink:
            if is_blinking(
                raw,
                extracted,
                self.config,
                prev_max_blink=prev_blink,
                open_aspect_baseline=self._open_aspect_baseline,
            ):
                self._in_blink = True
                self._blink_start_ts = ts
                self._blink_recovery_streak = 0
                self._blink_recovery_start_ts = None
                self._squint_escape_start_ts = None
                if self._pre_blink_anchor is not None:
                    self._last_valid_x, self._last_valid_y = self._pre_blink_anchor
                return GazePoint(
                    x=self._last_valid_x,
                    y=self._last_valid_y,
                    confidence=0.25,
                    timestamp=ts,
                    state=TrackingState.BLINKING,
                )
        else:
            cleared = is_blink_cleared(
                raw,
                extracted,
                self.config,
                prev_max_blink=prev_blink,
                open_aspect_baseline=self._open_aspect_baseline,
                open_blink_baseline=self._open_blink_baseline,
                prev_bino_v=prev_bino_v,
            )
            # Safety escape: if user switched to a steady mild squint (>400ms open), do not stick
            if not cleared:
                mild_open = (
                    max_blink < self.config.blink_exit_threshold
                    and min_aspect >= self.config.min_eye_aspect_ratio
                    and (
                        self._open_aspect_baseline is None
                        or min_aspect >= self._open_aspect_baseline * 0.70
                    )
                )
                if mild_open:
                    if self._squint_escape_start_ts is None:
                        self._squint_escape_start_ts = ts
                    elif ts - self._squint_escape_start_ts >= 400:
                        cleared = True
                else:
                    self._squint_escape_start_ts = None

            if cleared:
                if self._blink_recovery_streak == 0:
                    self._blink_recovery_start_ts = ts
                self._blink_recovery_streak += 1
                recovery_elapsed_ms = ts - (
                    self._blink_recovery_start_ts
                    if self._blink_recovery_start_ts is not None
                    else ts
                )
                if (
                    self._blink_recovery_streak >= max(1, self.config.blink_recovery_frames)
                    and recovery_elapsed_ms >= self.config.blink_recovery_min_ms
                ):
                    self._in_blink = False
                    self._blink_start_ts = None
                    self._blink_recovery_streak = 0
                    self._blink_recovery_start_ts = None
                    self._squint_escape_start_ts = None
                    # Re-anchor filter at clean pre-blink position (zero velocity, no alpha=1.0 jump)
                    self._filter.reanchor(
                        self._last_valid_x, self._last_valid_y, max(0, ts - 33)
                    )
                else:
                    return GazePoint(
                        x=self._last_valid_x,
                        y=self._last_valid_y,
                        confidence=0.25,
                        timestamp=ts,
                        state=TrackingState.BLINKING,
                    )
            else:
                self._blink_recovery_streak = 0
                self._blink_recovery_start_ts = None
                held_ms = ts - (self._blink_start_ts if self._blink_start_ts is not None else ts)
                blink_conf = 0.25 if held_ms <= self.config.max_blink_hold_ms else 0.05
                return GazePoint(
                    x=self._last_valid_x,
                    y=self._last_valid_y,
                    confidence=blink_conf,
                    timestamp=ts,
                    state=TrackingState.BLINKING,
                )

        # Face re-entry settling gate: suppress distorted camera-edge frames after face loss
        if self._needs_reentry_settle:
            self._reentry_valid_streak += 1
            if self._reentry_valid_streak < self.config.reentry_settle_frames:
                return GazePoint(
                    x=self._last_valid_x,
                    y=self._last_valid_y,
                    confidence=0.20,
                    timestamp=ts,
                    state=TrackingState.LOW_LIGHT_OR_OCCLUDED,
                )
            self._needs_reentry_settle = False
            self._filter.reset()

        if self._profile is None:
            raw_x = _clamp01(extracted.vector[0])
            raw_y = _clamp01(0.5 + extracted.vector[1] * 2.5)
            sx, sy = self._filter.filter(raw_x, raw_y, ts)
            sx, sy = _clamp01(sx), _clamp01(sy)
            self._last_valid_x, self._last_valid_y = sx, sy
            self._update_open_eye_baseline(max_blink, min_aspect, sx, sy)
            conf = estimate_confidence(raw, extracted, None, self.config)
            return GazePoint(
                x=sx,
                y=sy,
                confidence=conf,
                timestamp=ts,
                state=TrackingState.UNCALIBRATED,
            )

        # Evaluate jaw-free posture/distance drift relative to calibrated envelope
        drift_ratio, reason = compute_posture_drift(
            raw, extracted, self._profile, self.config
        )
        if self._in_posture_drift:
            if drift_ratio < 0.85:
                self._in_posture_drift = False
                self._drift_start_ts = None
                self.last_drift_reason = None
            elif reason is not None:
                self.last_drift_reason = reason
        else:
            if drift_ratio >= 1.6:
                self._in_posture_drift = True
                self.last_drift_reason = reason
            elif drift_ratio >= 1.0:
                if self._drift_start_ts is None:
                    self._drift_start_ts = ts
                elif ts - self._drift_start_ts >= self.config.posture_drift_sustain_ms:
                    self._in_posture_drift = True
                    self.last_drift_reason = reason
            else:
                self._drift_start_ts = None
                self.last_drift_reason = None

        raw_x, raw_y = predict_from_profile(self._profile, extracted.vector)
        raw_x, raw_y = _clamp01(raw_x), _clamp01(raw_y)
        sx, sy = self._filter.filter(raw_x, raw_y, ts)
        sx, sy = _clamp01(sx), _clamp01(sy)

        self._last_valid_x, self._last_valid_y = sx, sy
        self._update_open_eye_baseline(max_blink, min_aspect, sx, sy)

        conf = estimate_confidence(raw, extracted, self._profile, self.config)
        if self._in_posture_drift:
            return GazePoint(
                x=sx,
                y=sy,
                confidence=min(conf, 0.25),
                timestamp=ts,
                state=TrackingState.POSTURE_DRIFT,
            )

        return GazePoint(
            x=sx,
            y=sy,
            confidence=conf,
            timestamp=ts,
            state=TrackingState.TRACKING,
        )

    def _update_open_eye_baseline(
        self,
        max_blink: float,
        min_aspect: float,
        sx: float,
        sy: float,
    ) -> None:
        """Update rolling open-eye aspect/blink baselines and clean pre-blink freeze anchor."""
        if max_blink < 0.22 and min_aspect >= self.config.min_eye_aspect_ratio:
            self._pre_blink_anchor = (sx, sy)
            if self._open_aspect_baseline is None:
                self._open_aspect_baseline = min_aspect
                self._open_blink_baseline = max_blink
            else:
                self._open_aspect_baseline = (
                    0.95 * self._open_aspect_baseline + 0.05 * min_aspect
                )
                assert self._open_blink_baseline is not None
                self._open_blink_baseline = (
                    0.95 * self._open_blink_baseline + 0.05 * max_blink
                )
