"""MediaPipe Face Landmarker wrapper for local desktop webcam prototyping."""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

from .feature_engineering import extract_euler_from_matrix4x4
from .models import RawFaceFeatures

DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


def ensure_face_landmarker_model(model_path: str | Path) -> Path:
    """Ensure face_landmarker.task exists locally, downloading it if absent."""
    path = Path(model_path)
    if path.exists() and path.stat().st_size > 100_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(DEFAULT_MODEL_URL, path)
    return path


class MediaPipeWebcamSource:
    """Runs MediaPipe Tasks Face Landmarker on local webcam RGB frames.

    Optional runtime dependencies: `mediapipe` and `opencv-python`.
    All processing happens strictly locally on the device.
    """

    def __init__(
        self,
        model_path: str | Path = "models/face_landmarker.task",
        camera_index: int = 0,
        frame_width: int = 640,
        frame_height: int = 480,
        mirror_horizontal: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.camera_index = camera_index
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.mirror_horizontal = mirror_horizontal
        self._cap = None
        self._landmarker = None
        self._last_video_ts_ms = 0
        self.last_inference_latency_ms: float = 0.0

    def open(self) -> None:
        try:
            import cv2
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
        except ImportError as exc:
            raise RuntimeError(
                "Webcam mode requires 'mediapipe' and 'opencv-python'. "
                "Install with: pip install -r requirements.txt"
            ) from exc

        model_file = ensure_face_landmarker_model(self.model_path)

        base_options = mp_python.BaseOptions(model_asset_path=str(model_file))
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)

        cap = cv2.VideoCapture(self.camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open front camera index {self.camera_index}.")
        self._cap = cap
        self._cv2 = cv2
        self._mp = mp

    def read_frame(self) -> tuple[object | None, RawFaceFeatures]:
        """Capture one frame and return (bgr_frame, RawFaceFeatures)."""
        if self._cap is None or self._landmarker is None:
            raise RuntimeError("Call open() before read_frame().")

        ok, frame = self._cap.read()
        ts_ms = int(time.time() * 1000)
        if not ok or frame is None:
            return None, RawFaceFeatures(timestamp_ms=ts_ms, face_detected=False)

        if self.mirror_horizontal:
            frame = self._cv2.flip(frame, 1)

        import numpy as np

        rgb = np.ascontiguousarray(self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB))
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        # Strictly monotonic timestamp required by MediaPipe VIDEO mode
        mono_ms = int(time.monotonic() * 1000)
        video_ts_ms = max(mono_ms, self._last_video_ts_ms + 1)
        self._last_video_ts_ms = video_ts_ms

        t0 = time.perf_counter()
        result = self._landmarker.detect_for_video(mp_image, video_ts_ms)
        self.last_inference_latency_ms = (time.perf_counter() - t0) * 1000.0

        if not result.face_landmarks:
            return frame, RawFaceFeatures(timestamp_ms=ts_ms, face_detected=False)

        lm = result.face_landmarks[0]
        if len(lm) < 478:
            return frame, RawFaceFeatures(timestamp_ms=ts_ms, face_detected=False)

        bs: dict[str, float] = {}
        if result.face_blendshapes:
            for cat in result.face_blendshapes[0]:
                bs[cat.category_name] = float(cat.score)

        yaw, pitch, roll = 0.0, 0.0, 0.0
        if result.facial_transformation_matrixes:
            mat = result.facial_transformation_matrixes[0].flatten().tolist()
            yaw, pitch, roll = extract_euler_from_matrix4x4(mat)

        raw = RawFaceFeatures(
            timestamp_ms=ts_ms,
            face_detected=True,
            eye1_outer_x=float(lm[33].x),
            eye1_outer_y=float(lm[33].y),
            eye1_inner_x=float(lm[133].x),
            eye1_inner_y=float(lm[133].y),
            eye1_upper_x=float(lm[159].x),
            eye1_upper_y=float(lm[159].y),
            eye1_lower_x=float(lm[145].x),
            eye1_lower_y=float(lm[145].y),
            eye1_iris_x=float(lm[468].x),
            eye1_iris_y=float(lm[468].y),
            eye2_inner_x=float(lm[362].x),
            eye2_inner_y=float(lm[362].y),
            eye2_outer_x=float(lm[263].x),
            eye2_outer_y=float(lm[263].y),
            eye2_upper_x=float(lm[386].x),
            eye2_upper_y=float(lm[386].y),
            eye2_lower_x=float(lm[374].x),
            eye2_lower_y=float(lm[374].y),
            eye2_iris_x=float(lm[473].x),
            eye2_iris_y=float(lm[473].y),
            eye_blink_left=bs.get("eyeBlinkLeft", 0.0),
            eye_blink_right=bs.get("eyeBlinkRight", 0.0),
            eye_look_in_left=bs.get("eyeLookInLeft", 0.0),
            eye_look_out_left=bs.get("eyeLookOutLeft", 0.0),
            eye_look_up_left=bs.get("eyeLookUpLeft", 0.0),
            eye_look_down_left=bs.get("eyeLookDownLeft", 0.0),
            eye_look_in_right=bs.get("eyeLookInRight", 0.0),
            eye_look_out_right=bs.get("eyeLookOutRight", 0.0),
            eye_look_up_right=bs.get("eyeLookUpRight", 0.0),
            eye_look_down_right=bs.get("eyeLookDownRight", 0.0),
            head_yaw=yaw,
            head_pitch=pitch,
            head_roll=roll,
        )
        return frame, raw

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
