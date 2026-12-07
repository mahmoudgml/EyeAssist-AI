"""Verify shared/golden_test_vectors.json stays in sync with the Python engine."""

import json
from pathlib import Path

import pytest
from eye_assist_gaze.engine import GazeEngine
from eye_assist_gaze.feature_engineering import extract_features
from eye_assist_gaze.models import RawFaceFeatures
from eye_assist_gaze.ridge_calibrator import RidgeCalibrator


def test_golden_vectors_file_matches_python_engine() -> None:
    golden_path = Path(__file__).resolve().parents[2] / "shared" / "golden_test_vectors.json"
    assert golden_path.exists(), "shared/golden_test_vectors.json must exist"

    data = json.loads(golden_path.read_text(encoding="utf-8"))
    calibrator = RidgeCalibrator()
    for target in data["calibrationTargets"]:
        frames = [RawFaceFeatures.from_dict(f) for f in target["frames"]]
        calibrator.add_target_frames(target["targetX"], target["targetY"], frames)

    profile, report = calibrator.fit(metadata={"source": "golden_vectors_v1"})
    assert report.mean_normalized_error == pytest.approx(
        data["expectedReport"]["meanNormalizedError"], abs=1e-9
    )

    engine = GazeEngine(profile=profile)
    for step in data["inferenceSequence"]:
        raw = RawFaceFeatures.from_dict(step["input"])
        if step["expectedFeatures"]:
            assert extract_features(raw).vector == pytest.approx(step["expectedFeatures"], abs=1e-9)
        out = engine.process_frame(raw)
        exp = step["expectedOutput"]
        assert out.state.value == exp["state"]
        assert out.x == pytest.approx(exp["x"], abs=1e-9)
        assert out.y == pytest.approx(exp["y"], abs=1e-9)
        assert out.confidence == pytest.approx(exp["confidence"], abs=1e-9)
