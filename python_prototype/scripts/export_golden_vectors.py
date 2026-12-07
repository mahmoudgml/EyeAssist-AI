"""Export deterministic v2 golden test vectors for Python <-> Dart mathematical parity."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eye_assist_gaze.engine import GazeEngine
from eye_assist_gaze.feature_engineering import extract_features
from eye_assist_gaze.mock_source import (
    generate_synthetic_face_features,
    standard_calibration_grid,
)
from eye_assist_gaze.models import GazeTrackerConfig, RawFaceFeatures
from eye_assist_gaze.ridge_calibrator import RidgeCalibrator


def build_golden_vectors() -> dict:
    rng = random.Random(42)
    calibrator = RidgeCalibrator()
    calibration_targets = []
    ts = 1765000000000

    # Stationary-head calibration (tiny natural micro-jitter only)
    for tx, ty in standard_calibration_grid(9):
        frames = []
        for _ in range(12):
            ts += 33
            raw = generate_synthetic_face_features(
                tx,
                ty,
                ts,
                head_yaw=rng.uniform(-0.02, 0.02),
                head_pitch=rng.uniform(-0.02, 0.02),
                head_roll=rng.uniform(-0.01, 0.01),
                face_shift_x=rng.uniform(-0.005, 0.005),
                face_shift_y=rng.uniform(-0.005, 0.005),
                noise_std=0.003,
                rng=rng,
            )
            frames.append(raw)
        calibrator.add_target_frames(tx, ty, frames)
        calibration_targets.append(
            {
                "targetX": tx,
                "targetY": ty,
                "frames": [f.to_dict() for f in frames],
            }
        )

    profile, report = calibrator.fit(metadata={"source": "golden_vectors_v3"})
    config = GazeTrackerConfig()
    engine = GazeEngine(config=config, profile=profile)

    # Sequence covering:
    #   1-2: normal tracking
    #   3: talking (jaw head_pitch=+0.22 rad) + small posture shift + head roll
    #   4: blink hold
    #   5: resume after blink
    #   6: face lost
    #   7-8: 2 re-entry settling frames (suppressed)
    #   9: 3rd re-entry frame unlocks clean tracking
    #   10: severe posture drift (face_shift_x=+0.26 -> immediate posture_drift)
    #   11: return to calibrated zone -> automatic recovery to tracking
    raw_steps: list[RawFaceFeatures] = []

    def next_ts(delta: int = 33) -> int:
        nonlocal ts
        ts += delta
        return ts

    raw_steps.append(generate_synthetic_face_features(0.25, 0.25, next_ts()))
    raw_steps.append(generate_synthetic_face_features(0.25, 0.25, next_ts()))
    raw_steps.append(
        generate_synthetic_face_features(
            0.75,
            0.30,
            next_ts(),
            head_pitch=0.22,
            head_roll=0.08,
            face_shift_x=0.03,
            face_shift_y=-0.03,
        )
    )
    # Realistic multi-frame blink: onset -> closure -> reopening -> 3-frame settle -> open
    raw_steps.append(
        generate_synthetic_face_features(
            0.75, 0.85, next_ts(), blink_left=0.34, blink_right=0.34
        )
    )
    raw_steps.append(
        generate_synthetic_face_features(
            0.75, 0.95, next_ts(), blink_left=0.85, blink_right=0.88
        )
    )
    raw_steps.append(
        generate_synthetic_face_features(
            0.75, 0.80, next_ts(), blink_left=0.28, blink_right=0.27
        )
    )
    raw_steps.append(
        generate_synthetic_face_features(
            0.75, 0.30, next_ts(), blink_left=0.06, blink_right=0.06
        )
    )
    raw_steps.append(
        generate_synthetic_face_features(
            0.75, 0.30, next_ts(), blink_left=0.05, blink_right=0.05
        )
    )
    raw_steps.append(
        generate_synthetic_face_features(
            0.75, 0.30, next_ts(), blink_left=0.04, blink_right=0.04
        )
    )
    raw_steps.append(RawFaceFeatures(timestamp_ms=next_ts(), face_detected=False))
    raw_steps.append(generate_synthetic_face_features(0.10, 0.95, next_ts()))  # settle 1/3
    raw_steps.append(generate_synthetic_face_features(0.48, 0.78, next_ts()))  # settle 2/3
    raw_steps.append(generate_synthetic_face_features(0.50, 0.80, next_ts()))  # settle 3/3 -> tracking
    raw_steps.append(
        generate_synthetic_face_features(0.50, 0.50, next_ts(), face_shift_x=0.26)
    )
    raw_steps.append(
        generate_synthetic_face_features(0.50, 0.50, next_ts(), face_shift_x=0.01)
    )

    sequence = []
    for raw in raw_steps:
        feats = extract_features(raw).vector if raw.face_detected else []
        gaze = engine.process_frame(raw)
        sequence.append(
            {
                "input": raw.to_dict(),
                "expectedFeatures": feats,
                "expectedOutput": {
                    "x": gaze.x,
                    "y": gaze.y,
                    "confidence": gaze.confidence,
                    "timestamp": gaze.timestamp,
                    "state": gaze.state.value,
                },
            }
        )

    return {
        "schemaVersion": 3,
        "calibrationTargets": calibration_targets,
        "expectedProfile": profile.to_json_dict(),
        "expectedReport": {
            "isAcceptable": report.is_acceptable,
            "meanNormalizedError": report.mean_normalized_error,
            "horizontalError": report.horizontal_error,
            "verticalError": report.vertical_error,
            "validSamplesUsed": report.valid_samples_used,
            "selectedLambdaX": report.selected_lambda_x,
            "selectedLambdaY": report.selected_lambda_y,
        },
        "inferenceSequence": sequence,
    }


def main() -> None:
    out_path = ROOT.parent / "shared" / "golden_test_vectors.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_golden_vectors()
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote v3 golden test vectors to {out_path}")


if __name__ == "__main__":
    main()
