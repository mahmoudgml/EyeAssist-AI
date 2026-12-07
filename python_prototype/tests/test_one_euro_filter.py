"""Unit tests for One-Euro temporal smoothing filter."""

import math
import random

from eye_assist_gaze.one_euro_filter import OneEuroFilter1D, OneEuroFilter2D


def test_one_euro_suppresses_fixation_jitter() -> None:
    rng = random.Random(123)
    filt = OneEuroFilter1D(min_cutoff=1.0, beta=0.05)

    raw_samples = [0.5 + rng.gauss(0.0, 0.025) for _ in range(90)]
    filtered = [filt.filter(v, i / 30.0) for i, v in enumerate(raw_samples)]

    # Measure variance on steady-state tail
    raw_var = sum((v - 0.5) ** 2 for v in raw_samples[20:]) / 70.0
    filt_var = sum((v - 0.5) ** 2 for v in filtered[20:]) / 70.0
    assert filt_var < raw_var * 0.35


def test_one_euro_responds_faster_on_large_saccade_with_beta() -> None:
    slow = OneEuroFilter1D(min_cutoff=1.0, beta=0.0)
    adaptive = OneEuroFilter1D(min_cutoff=1.0, beta=0.5)

    # Settle at 0.1
    for i in range(15):
        slow.filter(0.1, i / 30.0)
        adaptive.filter(0.1, i / 30.0)

    # Jump to 0.9
    val_slow = slow.filter(0.9, 15 / 30.0)
    val_adaptive = adaptive.filter(0.9, 15 / 30.0)
    assert val_adaptive > val_slow


def test_one_euro_2d_reset() -> None:
    filt = OneEuroFilter2D()
    x1, y1 = filt.filter(0.2, 0.8, 1000)
    assert math.isclose(x1, 0.2) and math.isclose(y1, 0.8)
    filt.reset()
    x2, y2 = filt.filter(0.9, 0.1, 1033)
    assert math.isclose(x2, 0.9) and math.isclose(y2, 0.1)
