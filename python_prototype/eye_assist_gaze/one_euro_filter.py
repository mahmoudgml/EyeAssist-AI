"""Adaptive One-Euro Filter for smooth fixation and responsive saccades.

Reference: Casiez, Roussel, Vogel (CHI 2012), "1€ Filter: A Simple Speed-based
Low-pass Filter for Noisy Input in Interactive Systems".
"""

from __future__ import annotations

import math


class _LowPassFilter:
    def __init__(self) -> None:
        self._initialized = False
        self._y = 0.0

    @property
    def last_value(self) -> float:
        return self._y

    def reset(self) -> None:
        self._initialized = False
        self._y = 0.0

    def filter(self, value: float, alpha: float) -> float:
        if not self._initialized:
            self._initialized = True
            self._y = value
            return value
        self._y = alpha * value + (1.0 - alpha) * self._y
        return self._y


class OneEuroFilter1D:
    """Single-axis One-Euro filter."""

    def __init__(
        self,
        min_cutoff: float = 0.45,
        beta: float = 0.35,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_filter = _LowPassFilter()
        self._dx_filter = _LowPassFilter()
        self._last_timestamp_sec: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def reset(self) -> None:
        self._x_filter.reset()
        self._dx_filter.reset()
        self._last_timestamp_sec = None

    def reanchor(self, value: float, timestamp_sec: float) -> None:
        """Seed the filter at a known clean value with zero velocity (avoids alpha=1.0 spike)."""
        self._x_filter.reset()
        self._dx_filter.reset()
        self._x_filter.filter(value, 1.0)
        self._dx_filter.filter(0.0, 1.0)
        self._last_timestamp_sec = timestamp_sec

    def filter(self, value: float, timestamp_sec: float) -> float:
        if self._last_timestamp_sec is None:
            self._last_timestamp_sec = timestamp_sec
            self._dx_filter.filter(0.0, 1.0)
            return self._x_filter.filter(value, 1.0)

        dt = timestamp_sec - self._last_timestamp_sec
        if dt <= 1e-6:
            dt = 1.0 / 30.0
        self._last_timestamp_sec = timestamp_sec

        d_value = (value - self._x_filter.last_value) / dt
        ed_value = self._dx_filter.filter(d_value, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(ed_value)
        return self._x_filter.filter(value, self._alpha(cutoff, dt))


class OneEuroFilter2D:
    """Independent X/Y One-Euro filter for 2D normalized gaze coordinates."""

    def __init__(
        self,
        min_cutoff: float = 0.45,
        beta: float = 0.35,
        d_cutoff: float = 1.0,
    ) -> None:
        self._fx = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fy = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()

    def reanchor(self, x: float, y: float, timestamp_ms: int) -> None:
        t_sec = timestamp_ms / 1000.0
        self._fx.reanchor(x, t_sec)
        self._fy.reanchor(y, t_sec)

    def filter(self, x: float, y: float, timestamp_ms: int) -> tuple[float, float]:
        t_sec = timestamp_ms / 1000.0
        return self._fx.filter(x, t_sec), self._fy.filter(y, t_sec)
