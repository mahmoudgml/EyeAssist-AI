"""Interactive local webcam prototype for calibration, live gaze visualization,
posture-drift detection, JSON streaming, and unseen-target accuracy evaluation.
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from collections import deque
from pathlib import Path

from eye_assist_gaze.engine import GazeEngine
from eye_assist_gaze.evaluation import TargetObservation, compute_evaluation_summary
from eye_assist_gaze.mediapipe_source import MediaPipeWebcamSource
from eye_assist_gaze.mock_source import (
    evaluate_unseen_grid_points,
    standard_calibration_grid,
)
from eye_assist_gaze.models import CalibrationProfile, GazeTrackerConfig, TrackingState
from eye_assist_gaze.ridge_calibrator import RidgeCalibrator


def _detect_screen_resolution(default_w: int, default_h: int) -> tuple[int, int]:
    """Query native primary display resolution on Windows when fullscreen is enabled."""
    if sys.platform == "win32":
        import contextlib
        import ctypes

        with contextlib.suppress(OSError, AttributeError):
            user32 = ctypes.windll.user32
            with contextlib.suppress(OSError, AttributeError):
                user32.SetProcessDPIAware()
            w = int(user32.GetSystemMetrics(0))
            h = int(user32.GetSystemMetrics(1))
            if w > 0 and h > 0:
                return w, h
    return default_w, default_h


def run_prototype(args: argparse.Namespace) -> None:
    import cv2
    import numpy as np

    config = GazeTrackerConfig(
        smoothing_min_cutoff=args.min_cutoff,
        smoothing_beta=args.beta,
        blink_threshold=args.blink_threshold,
    )
    engine = GazeEngine(config=config)
    calibrator = RidgeCalibrator()

    if args.load_profile and Path(args.load_profile).exists():
        try:
            profile = CalibrationProfile.from_json(
                Path(args.load_profile).read_text(encoding="utf-8")
            )
            engine.set_profile(profile)
            print(f"Loaded calibration profile v{profile.version} from {args.load_profile}")
        except ValueError as exc:
            print(f"WARNING: Could not load {args.load_profile}: {exc}")

    source = MediaPipeWebcamSource(
        model_path=args.model_path,
        camera_index=args.camera_index,
    )
    source.open()

    if args.fullscreen and args.width == 1280 and args.height == 720:
        width, height = _detect_screen_resolution(args.width, args.height)
    else:
        width, height = args.width, args.height

    win_name = "EyeAssist Gaze Prototype (C=Calibrate, E=Evaluate, Q=Quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    if args.fullscreen:
        cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    else:
        cv2.resizeWindow(win_name, width, height)

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    frame_times: deque[float] = deque(maxlen=60)
    latencies_ms: deque[float] = deque(maxlen=120)

    def current_fps() -> float:
        if len(frame_times) < 2:
            return 0.0
        elapsed = frame_times[-1] - frame_times[0]
        return (len(frame_times) - 1) / elapsed if elapsed > 1e-6 else 0.0

    def run_calibration(points_count: int) -> None:
        calibrator.reset()
        targets = standard_calibration_grid(
            points_count,
            include_center_tolerance=args.center_tolerance,
        )
        for idx, (tx, ty) in enumerate(targets, start=1):
            is_tolerance_dot = args.center_tolerance and idx == len(targets)
            px, py = int(tx * width), int(ty * height)
            label = (
                f"Optional Center Comfort Check {idx}/{len(targets)} — Look naturally at dot"
                if is_tolerance_dot
                else f"Calibration {idx}/{len(targets)} — Look at dot"
            )

            t_start = time.monotonic()
            while time.monotonic() - t_start < 0.45:
                source.read_frame()
                canvas.fill(0)
                cv2.circle(canvas, (px, py), 18, (0, 215, 255), -1)
                cv2.putText(
                    canvas,
                    label,
                    (30, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (230, 230, 230),
                    2,
                )
                cv2.imshow(win_name, canvas)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    return

            cap_duration = 1.5 if is_tolerance_dot else 1.0
            captured = []
            t_cap = time.monotonic()
            while time.monotonic() - t_cap < cap_duration:
                _, raw = source.read_frame()
                captured.append(raw)
                progress = min(1.0, (time.monotonic() - t_cap) / cap_duration)
                canvas.fill(0)
                cv2.circle(canvas, (px, py), 16, (0, 255, 120), -1)
                cv2.ellipse(
                    canvas,
                    (px, py),
                    (26, 26),
                    0,
                    0,
                    int(360 * progress),
                    (255, 255, 255),
                    3,
                )
                cv2.imshow(win_name, canvas)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    return

            valid_n = calibrator.add_target_frames(
                tx,
                ty,
                captured,
                blink_threshold=config.blink_threshold,
                min_eye_width=config.min_eye_width,
                min_eye_aspect_ratio=config.min_eye_aspect_ratio,
            )
            print(f"Target {idx}/{len(targets)} ({tx:.2f}, {ty:.2f}): {valid_n} valid frames")

        profile, report = calibrator.fit(
            metadata={
                "grid_points": points_count,
                "center_tolerance_included": bool(args.center_tolerance),
            }
        )
        engine.set_profile(profile)
        print(
            f"Calibration complete (v{profile.version}) | acceptable={report.is_acceptable} | "
            f"CV error={report.mean_normalized_error:.4f} "
            f"(X={report.horizontal_error:.4f}, Y={report.vertical_error:.4f}) | "
            f"samples={report.valid_samples_used}"
        )
        if report.warning_message:
            print(f"WARNING: {report.warning_message}")
        if args.save_profile:
            out_file = Path(args.save_profile)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(profile.to_json(), encoding="utf-8")
            print(f"Saved calibration profile to {out_file}")

    def run_evaluation() -> None:
        if not engine.is_calibrated:
            print("Please calibrate first (press C) before running evaluation.")
            return
        targets = evaluate_unseen_grid_points()
        observations: list[TargetObservation] = []
        eval_latencies: list[float] = []
        eval_t0 = time.monotonic()
        eval_frames = 0

        for idx, (tx, ty) in enumerate(targets, start=1):
            px, py = int(tx * width), int(ty * height)
            # 900ms settle window: allows visual acquisition + saccade + full filter convergence
            t_start = time.monotonic()
            while time.monotonic() - t_start < 0.90:
                _, raw = source.read_frame()
                engine.process_frame(raw)
                eval_frames += 1
                canvas.fill(0)
                cv2.circle(canvas, (px, py), 14, (255, 160, 0), -1)
                cv2.putText(
                    canvas,
                    f"Eval Target {idx}/{len(targets)} — Focus on solid dot",
                    (30, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (230, 230, 230),
                    2,
                )
                cv2.imshow(win_name, canvas)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    return

            preds: list[tuple[float, float]] = []
            t_cap = time.monotonic()
            while time.monotonic() - t_cap < 0.85:
                t_loop = time.perf_counter()
                _, raw = source.read_frame()
                gaze = engine.process_frame(raw)
                eval_latencies.append((time.perf_counter() - t_loop) * 1000.0)
                eval_frames += 1

                if gaze.state == TrackingState.TRACKING and gaze.confidence >= 0.50:
                    preds.append((gaze.x, gaze.y))
                # Hide live gaze cursor during accuracy sampling to prevent peripheral distraction
                canvas.fill(0)
                cv2.circle(canvas, (px, py), 14, (80, 220, 255), -1)
                cv2.imshow(win_name, canvas)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    return

            if preds:
                import math

                mx = sum(p[0] for p in preds) / len(preds)
                my = sum(p[1] for p in preds) / len(preds)
                jit_norm = math.sqrt(
                    sum((p[0] - mx) ** 2 + (p[1] - my) ** 2 for p in preds) / len(preds)
                )
                jit_px = math.sqrt(
                    sum(
                        ((p[0] - mx) * width) ** 2 + ((p[1] - my) * height) ** 2
                        for p in preds
                    )
                    / len(preds)
                )
                observations.append(
                    TargetObservation(
                        target_x=tx,
                        target_y=ty,
                        predicted_x=mx,
                        predicted_y=my,
                        sample_count=len(preds),
                        jitter_std_norm=jit_norm,
                        jitter_std_px=jit_px,
                    )
                )

        if observations:
            eval_elapsed = max(time.monotonic() - eval_t0, 1e-6)
            summary = compute_evaluation_summary(
                observations,
                screen_width_px=width,
                screen_height_px=height,
                frame_latencies_ms=eval_latencies,
                measured_fps=eval_frames / eval_elapsed,
                device_info={
                    "os": platform.platform(),
                    "python": platform.python_version(),
                    "cameraIndex": args.camera_index,
                    "calibrationPoints": args.points,
                    "profileVersion": engine.profile.version if engine.profile else None,
                },
            )
            report_json = summary.to_json()
            print("Unseen-Target Evaluation Summary:\n", report_json)
            if args.eval_output:
                eval_path = Path(args.eval_output)
                eval_path.parent.mkdir(parents=True, exist_ok=True)
                eval_path.write_text(report_json, encoding="utf-8")
                print(f"Saved evaluation report to {eval_path}")

    try:
        while True:
            t_loop = time.perf_counter()
            _, raw = source.read_frame()
            gaze = engine.process_frame(raw)
            latencies_ms.append((time.perf_counter() - t_loop) * 1000.0)
            frame_times.append(time.monotonic())

            if args.print_json:
                print(gaze.to_json())

            canvas.fill(0)
            gx, gy = int(gaze.x * width), int(gaze.y * height)
            if gaze.state == TrackingState.POSTURE_DRIFT:
                color = (0, 60, 255)  # Red warning ring — selection unsafe
            elif gaze.confidence >= 0.6:
                color = (0, 255, 100)
            else:
                color = (0, 165, 255)

            cv2.circle(canvas, (gx, gy), 18, color, 3)
            cv2.circle(canvas, (gx, gy), 4, color, -1)

            avg_lat = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
            hud = (
                f"state={gaze.state.value}  x={gaze.x:.2f}  y={gaze.y:.2f}  "
                f"conf={gaze.confidence:.2f}  fps={current_fps():.1f}  "
                f"lat={avg_lat:.1f}ms  [C: Calibrate | E: Evaluate | Q: Quit]"
            )
            cv2.putText(canvas, hud, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 2)

            if gaze.state == TrackingState.POSTURE_DRIFT and engine.last_drift_reason:
                cv2.putText(
                    canvas,
                    f"POSTURE DRIFT: {engine.last_drift_reason}",
                    (20, 72),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (60, 120, 255),
                    2,
                )

            cv2.imshow(win_name, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                run_calibration(args.points)
            if key == ord("e"):
                run_evaluation()
    finally:
        source.close()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="EyeAssist Phase 1 Webcam Gaze Prototype (v2)")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--model-path", type=str, default="models/face_landmarker.task")
    parser.add_argument("--points", type=int, choices=[5, 9], default=9)
    parser.add_argument(
        "--center-tolerance",
        action="store_true",
        help="Append an optional final center-screen comfort check (no head movement required).",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--min-cutoff", type=float, default=0.45)
    parser.add_argument("--beta", type=float, default=0.35)
    parser.add_argument("--blink-threshold", type=float, default=0.42)
    parser.add_argument("--save-profile", type=str, default="")
    parser.add_argument("--load-profile", type=str, default="")
    parser.add_argument("--eval-output", type=str, default="")
    parser.add_argument("--print-json", action="store_true")
    args = parser.parse_args()
    run_prototype(args)


if __name__ == "__main__":
    main()
