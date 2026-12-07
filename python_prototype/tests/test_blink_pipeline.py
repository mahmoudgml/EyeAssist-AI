"""Tests verifying blink onset, full closure, reopening, recovery, and zero downward jump."""

from __future__ import annotations

import random
from pathlib import Path

from eye_assist_gaze.engine import GazeEngine
from eye_assist_gaze.mock_source import (
    generate_synthetic_face_features,
    standard_calibration_grid,
)
from eye_assist_gaze.models import CalibrationProfile, TrackingState
from eye_assist_gaze.ridge_calibrator import RidgeCalibrator


def _fit_v3_profile() -> CalibrationProfile:
    rng = random.Random(515)
    cal = RidgeCalibrator()
    ts = 1000
    for tx, ty in standard_calibration_grid(9):
        frames = [
            generate_synthetic_face_features(tx, ty, ts + i * 33, noise_std=0.002, rng=rng)
            for i in range(12)
        ]
        ts += 600
        cal.add_target_frames(tx, ty, frames)
    profile, report = cal.fit()
    assert report.is_acceptable
    return profile


def test_full_blink_lifecycle_onset_closure_reopening_never_jumps_downward() -> None:
    """Simulate a realistic 200ms blink at 30 FPS where occluded iris pulls predY to ~0.90."""
    engine = GazeEngine(profile=_fit_v3_profile())
    ts = 10_000

    # Establish steady open-eye fixation at upper screen (0.50, 0.25)
    pre_blink = None
    for _ in range(10):
        ts += 33
        pre_blink = engine.process_frame(
            generate_synthetic_face_features(
                0.50, 0.25, ts, blink_left=0.08, blink_right=0.08
            )
        )
    assert pre_blink is not None
    assert pre_blink.state == TrackingState.TRACKING
    pre_y = pre_blink.y
    assert abs(pre_y - 0.25) < 0.03

    # Realistic blink timeline:
    #   t0: onset (blink jumps 0.08 -> 0.34, occluded iris pulls true_y to 0.88!)
    #   t1-t2: full closure (blink 0.85, occluded iris pulls true_y to 0.98)
    #   t3: reopening (blink 0.28, partially occluded iris pulls true_y to 0.80)
    #   t4: iris just snapped back (|dv| > 0.015 -> unsettled)
    #   t5: settle 1/2 (0ms)
    #   t6: settle 2/2 (33ms >= 15ms) -> tracking resumes promptly with zero spike!
    blink_frames = [
        (0.88, 0.34, 0.34, TrackingState.BLINKING),
        (0.98, 0.85, 0.88, TrackingState.BLINKING),
        (0.98, 0.82, 0.84, TrackingState.BLINKING),
        (0.80, 0.28, 0.27, TrackingState.BLINKING),
        (0.27, 0.10, 0.10, TrackingState.BLINKING),  # iris just snapped back (|dv| > 0.015)
        (0.25, 0.09, 0.09, TrackingState.BLINKING),  # settle 1/2 (0ms)
        (0.25, 0.08, 0.08, TrackingState.TRACKING),  # settle 2/2 (33ms >= 15ms) -> tracking!
    ]

    for fake_y, bl, br, expected_state in blink_frames:
        ts += 33
        out = engine.process_frame(
            generate_synthetic_face_features(
                0.50, fake_y, ts, blink_left=bl, blink_right=br
            )
        )
        assert out.state == expected_state
        # CRITICAL: cursor must NEVER jump downward at any point during the blink
        assert abs(out.y - pre_y) < 0.03, f"Cursor jumped from {pre_y:.3f} to {out.y:.3f}"


def test_pre_onset_rollback_recovers_clean_anchor() -> None:
    """If 1 early frame has blink=0.24 before onset triggers, entering blink rolls back cleanly."""
    engine = GazeEngine(profile=_fit_v3_profile())
    ts = 20_000
    for _ in range(8):
        ts += 33
        clean = engine.process_frame(
            generate_synthetic_face_features(0.50, 0.30, ts, blink_left=0.06, blink_right=0.06)
        )

    # Slight pre-onset frame (0.24 < 0.26, >= 0.22 so it does NOT overwrite pre-blink anchor)
    ts += 33
    engine.process_frame(
        generate_synthetic_face_features(0.50, 0.55, ts, blink_left=0.24, blink_right=0.24)
    )

    # Next frame triggers blink -> freezes rolled back to clean pre-onset anchor!
    ts += 33
    frozen = engine.process_frame(
        generate_synthetic_face_features(0.50, 0.90, ts, blink_left=0.45, blink_right=0.45)
    )
    assert frozen.state == TrackingState.BLINKING
    assert frozen.y == clean.y


def test_sharp_aspect_ratio_closure_catches_lagging_blendshape_blink() -> None:
    """Even if MediaPipe blink blendshape lags at 0.18, a 50% eye-height collapse triggers BLINKING."""
    engine = GazeEngine(profile=_fit_v3_profile())
    ts = 30_000
    for _ in range(10):
        ts += 33
        steady = engine.process_frame(
            generate_synthetic_face_features(0.50, 0.30, ts, eye_opening_scale=1.0)
        )

    ts += 33
    out = engine.process_frame(
        generate_synthetic_face_features(
            0.50, 0.90, ts, eye_opening_scale=0.48, blink_left=0.18, blink_right=0.18
        )
    )
    assert out.state == TrackingState.BLINKING
    assert out.y == steady.y


def test_no_false_blink_during_downward_gaze_or_slight_squinting() -> None:
    """Looking at the bottom row or squinting slightly must remain in TRACKING (no false blinks)."""
    engine = GazeEngine(profile=_fit_v3_profile())
    ts = 40_000

    # Normal center gaze establishes open baseline
    for _ in range(10):
        ts += 33
        g = engine.process_frame(
            generate_synthetic_face_features(
                0.50, 0.50, ts, blink_left=0.08, blink_right=0.08, eye_opening_scale=1.0
            )
        )
        assert g.state == TrackingState.TRACKING

    # Gradually look down toward y=0.88 (natural mild upper lid lowering + blink=0.28)
    for step in range(1, 6):
        ts += 33
        frac = step / 5.0
        g = engine.process_frame(
            generate_synthetic_face_features(
                0.50,
                0.50 + 0.38 * frac,
                ts,
                blink_left=0.08 + 0.20 * frac,
                blink_right=0.08 + 0.20 * frac,
                eye_opening_scale=1.0 - 0.12 * frac,
            )
        )
        assert g.state == TrackingState.TRACKING

    # Hold slight steady squint at y=0.88
    for _ in range(8):
        ts += 33
        g = engine.process_frame(
            generate_synthetic_face_features(
                0.50,
                0.88,
                ts,
                blink_left=0.28,
                blink_right=0.28,
                eye_opening_scale=0.82,
            )
        )
        assert g.state == TrackingState.TRACKING
        assert g.y > 0.70


def test_existing_run3_v3_calibration_profile_remains_compatible() -> None:
    """Blink fix must preserve schema v3 so existing calibration_profile_run3.json loads cleanly."""
    run3_cal = (
        Path(__file__).resolve().parents[2]
        / "reports"
        / "run3_jitter"
        / "calibration_profile_run3.json"
    )
    assert run3_cal.exists(), "Run #3 calibration profile must be preserved"
    profile = CalibrationProfile.from_json(run3_cal.read_text(encoding="utf-8"))
    assert profile.version == 3
    engine = GazeEngine(profile=profile)
    assert engine.is_calibrated


def test_real_recorded_blink_trace_has_zero_post_blink_downward_spike() -> None:
    """Replay actual captured webcam blink_trace.csv (4 real blinks); emitted Y must never spike."""
    import csv

    from eye_assist_gaze.models import RawFaceFeatures

    repo_root = Path(__file__).resolve().parents[2]
    trace_path = repo_root / "reports" / "run3_jitter" / "blink_trace.csv"
    cal_path = repo_root / "reports" / "run3_jitter" / "calibration_profile_run3.json"
    assert trace_path.exists() and cal_path.exists()

    profile = CalibrationProfile.from_json(cal_path.read_text(encoding="utf-8"))
    engine = GazeEngine(profile=profile)

    max_emitted_y = 0.0
    tracking_resumes = 0
    prev_state = None
    open_delays_ms: list[int] = []
    t_open_ms: int | None = None

    with trace_path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            t_ms = int(row["t_ms"])
            bl = float(row["blink_l"])
            br = float(row["blink_r"])
            asp = float(row["aspect_min"])
            w = max(float(row["eye_w_min"]), 0.05)
            bino_v = float(row["bino_v"])
            bs_v = float(row["bino_bs_v"])

            h = asp * w
            cx, cy = profile.neutral_face_center_x, profile.neutral_face_center_y
            iod = profile.neutral_inter_ocular
            e1_ox = cx - 0.5 * iod
            e2_ox = cx + 0.5 * iod
            e1_ix = e1_ox + w
            e2_ix = e2_ox - w

            raw = RawFaceFeatures(
                timestamp_ms=1_000_000 + t_ms,
                face_detected=True,
                eye1_outer_x=e1_ox,
                eye1_outer_y=cy,
                eye1_inner_x=e1_ix,
                eye1_inner_y=cy,
                eye1_upper_x=0.5 * (e1_ox + e1_ix),
                eye1_upper_y=cy - 0.5 * h,
                eye1_lower_x=0.5 * (e1_ox + e1_ix),
                eye1_lower_y=cy + 0.5 * h,
                eye1_iris_x=e1_ox + 0.5 * w,
                eye1_iris_y=cy + bino_v * w,
                eye2_inner_x=e2_ix,
                eye2_inner_y=cy,
                eye2_outer_x=e2_ox,
                eye2_outer_y=cy,
                eye2_upper_x=0.5 * (e2_ix + e2_ox),
                eye2_upper_y=cy - 0.5 * h,
                eye2_lower_x=0.5 * (e2_ix + e2_ox),
                eye2_lower_y=cy + 0.5 * h,
                eye2_iris_x=e2_ix + 0.5 * w,
                eye2_iris_y=cy + bino_v * w,
                eye_blink_left=bl,
                eye_blink_right=br,
                eye_look_down_left=max(0.0, bs_v),
                eye_look_up_left=max(0.0, -bs_v),
                eye_look_down_right=max(0.0, bs_v),
                eye_look_up_right=max(0.0, -bs_v),
                head_yaw=profile.neutral_head_yaw,
            )
            base_a = engine._open_aspect_baseline
            if (
                prev_state == TrackingState.BLINKING
                and t_open_ms is None
                and base_a is not None
                and asp >= 0.85 * base_a
            ):
                t_open_ms = t_ms

            gaze = engine.process_frame(raw)
            max_emitted_y = max(max_emitted_y, gaze.y)
            if prev_state != TrackingState.BLINKING and gaze.state == TrackingState.BLINKING:
                t_open_ms = None
            elif prev_state == TrackingState.BLINKING and gaze.state == TrackingState.TRACKING:
                tracking_resumes += 1
                if t_open_ms is not None:
                    open_delays_ms.append(t_ms - t_open_ms)
            prev_state = gaze.state

    # Zero post-blink downward spike across all 4 real blinks AND prompt recovery (<= 40ms mean)!
    assert max_emitted_y < 0.02, f"Post-blink downward spike regressed: max_y={max_emitted_y:.3f}"
    assert tracking_resumes == 4, f"Expected all 4 real blinks to exit cleanly, got {tracking_resumes}"
    assert open_delays_ms and (sum(open_delays_ms) / len(open_delays_ms)) <= 40.0


def test_post_blink_new_target_responsiveness_latency() -> None:
    """After blinking, looking at a new target must exit BLINKING within <= 70ms and settle quickly."""
    engine = GazeEngine(profile=_fit_v3_profile())
    ts = 50_000
    for _ in range(12):
        ts += 33
        engine.process_frame(
            generate_synthetic_face_features(0.25, 0.30, ts, blink_left=0.08, blink_right=0.08)
        )

    for bl, fy in [(0.38, 0.85), (0.82, 0.95), (0.80, 0.95), (0.40, 0.80), (0.28, 0.55)]:
        ts += 33
        engine.process_frame(
            generate_synthetic_face_features(0.25, fy, ts, blink_left=bl, blink_right=bl)
        )

    t_reopen = ts + 33
    t_exit = None
    t_85pct = None
    for _ in range(15):
        ts += 33
        g = engine.process_frame(
            generate_synthetic_face_features(0.75, 0.30, ts, blink_left=0.08, blink_right=0.08)
        )
        assert abs(g.y - 0.30) < 0.02
        if t_exit is None and g.state == TrackingState.TRACKING:
            t_exit = ts - t_reopen
        if t_85pct is None and g.x >= 0.25 + 0.85 * 0.50:
            t_85pct = ts - t_reopen

    assert t_exit is not None and t_exit <= 70
    assert t_85pct is not None and t_85pct <= 250
