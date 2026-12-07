"""Capture a short frame-by-frame trace before, during, and after real blinks.

Read-only diagnostic tool: loads an existing v3 CalibrationProfile and logs
blink scores, eye aspect ratios, iris vertical ratio, vertical blendshape,
raw predicted Y, filtered emitted Y, and tracking state to CSV + console.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from eye_assist_gaze.engine import GazeEngine
from eye_assist_gaze.feature_engineering import extract_features
from eye_assist_gaze.mediapipe_source import MediaPipeWebcamSource
from eye_assist_gaze.models import CalibrationProfile, GazeTrackerConfig
from eye_assist_gaze.ridge_calibrator import predict_from_profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture per-frame blink trace from webcam")
    parser.add_argument(
        "--profile",
        type=str,
        default="reports/run3_jitter/calibration_profile_run3.json",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="reports/run3_jitter/blink_trace.csv",
    )
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--model-path", type=str, default="models/face_landmarker.task")
    parser.add_argument("--duration", type=float, default=6.0)
    args = parser.parse_args()

    profile = CalibrationProfile.from_json(Path(args.profile).read_text(encoding="utf-8"))
    engine = GazeEngine(config=GazeTrackerConfig(), profile=profile)
    source = MediaPipeWebcamSource(
        model_path=args.model_path,
        camera_index=args.camera_index,
    )
    source.open()

    print(
        f"Recording {args.duration:.1f}s blink trace using {args.profile}.\n"
        "Stare steadily at the UPPER-CENTER of your screen and blink naturally 2-3 times..."
    )

    rows: list[dict[str, object]] = []
    t0 = time.monotonic()
    prev_ts: int | None = None

    try:
        frame_idx = 0
        while time.monotonic() - t0 < args.duration:
            _, raw = source.read_frame()
            frame_idx += 1
            dt_ms = (raw.timestamp_ms - prev_ts) if prev_ts is not None else 0
            prev_ts = raw.timestamp_ms

            if raw.face_detected:
                ext = extract_features(raw)
                _raw_x, raw_y = predict_from_profile(profile, ext.vector)
                min_aspect = min(ext.eye1_aspect_ratio, ext.eye2_aspect_ratio)
                min_eye_w = min(ext.eye1_width, ext.eye2_width)
                bino_v = ext.vector[1]
                bino_bs_v = ext.vector[3]
            else:
                _raw_x, raw_y = float("nan"), float("nan")
                min_aspect, min_eye_w = 0.0, 0.0
                bino_v, bino_bs_v = 0.0, 0.0

            gaze = engine.process_frame(raw)
            rows.append(
                {
                    "frame": frame_idx,
                    "t_ms": int((time.monotonic() - t0) * 1000),
                    "dt_ms": dt_ms,
                    "state": gaze.state.value,
                    "blink_l": round(raw.eye_blink_left, 3),
                    "blink_r": round(raw.eye_blink_right, 3),
                    "aspect_min": round(min_aspect, 3),
                    "eye_w_min": round(min_eye_w, 4),
                    "bino_v": round(bino_v, 4),
                    "bino_bs_v": round(bino_bs_v, 3),
                    "raw_y": round(raw_y, 3) if raw.face_detected else "",
                    "emit_y": round(gaze.y, 3),
                    "emit_x": round(gaze.x, 3),
                    "conf": round(gaze.confidence, 2),
                }
            )
    finally:
        source.close()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} frames to {out_path}")

    # Print windows around any blink or elevated-blink frames
    interesting = set()
    for i, r in enumerate(rows):
        if r["state"] == "blinking" or max(float(r["blink_l"]), float(r["blink_r"])) >= 0.25:
            for k in range(max(0, i - 4), min(len(rows), i + 7)):
                interesting.add(k)

    if not interesting:
        print("No blink frames detected in capture (max blink stayed < 0.25).")
        return

    print("\nframe  t_ms   state      bL    bR   asp   bino_v  bs_v   raw_y  emit_y  conf")
    print("-" * 78)
    last_i = -2
    for i in sorted(interesting):
        if i > last_i + 1 and last_i >= 0:
            print("  ...")
        r = rows[i]
        print(
            f"{r['frame']:5d} {r['t_ms']:5d}  {r['state']!s:9s} "
            f"{float(r['blink_l']):.2f}  {float(r['blink_r']):.2f}  "
            f"{float(r['aspect_min']):.3f} {float(r['bino_v']):+.4f} {float(r['bino_bs_v']):+.3f} "
            f"{r['raw_y']!s:>6s}  {float(r['emit_y']):.3f}  {float(r['conf']):.2f}"
        )
        last_i = i


if __name__ == "__main__":
    main()
