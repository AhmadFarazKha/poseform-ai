"""COCO-17 pose keypoint loading and validation.

PoseForm consumes keypoint sequences produced *upstream* by a pose
estimator (YOLO-Pose, MediaPipe Pose, RTMPose, ...). It does not run a
pose model itself. Input is JSON:

    {
      "exercise": "squat",            // or "pushup"
      "fps": 30,
      "source": "yolo11-pose",        // free text, optional
      "synthetic": false,             // label generated data honestly
      "frames": [
        {"t": 0.0, "keypoints": [[x, y, confidence], ... x17]},
        ...
      ]
    }

Coordinates may be normalised (0-1) or pixels; joint angles are scale
invariant either way. A bare list of frames is also accepted. Each
keypoint may be [x, y], [x, y, confidence] or {"x":..,"y":..}.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

# COCO-17 keypoint order (YOLO-Pose / COCO person keypoints).
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
INDEX = {name: i for i, name in enumerate(KEYPOINT_NAMES)}


@dataclass
class Frame:
    t: float
    # 17 x (x, y, confidence)
    keypoints: list[tuple[float, float, float]]

    def point(self, name: str) -> tuple[float, float]:
        x, y, _ = self.keypoints[INDEX[name]]
        return (x, y)

    def confidence(self, name: str) -> float:
        return self.keypoints[INDEX[name]][2]


@dataclass
class Session:
    exercise: str
    fps: float
    frames: list[Frame]
    source: str = "unknown"
    synthetic: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        if len(self.frames) < 2:
            return 0.0
        return self.frames[-1].t - self.frames[0].t

    def mean_confidence(self) -> float:
        vals = [c for f in self.frames for _, _, c in f.keypoints]
        return sum(vals) / len(vals) if vals else 0.0


def _parse_keypoint(raw, frame_no: int, kp_no: int) -> tuple[float, float, float]:
    if isinstance(raw, dict):
        try:
            x, y = float(raw["x"]), float(raw["y"])
            conf = float(raw.get("confidence", raw.get("conf", 1.0)))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"frame {frame_no} keypoint {kp_no}: bad dict {raw!r}") from exc
    elif isinstance(raw, (list, tuple)) and len(raw) in (2, 3):
        try:
            x, y = float(raw[0]), float(raw[1])
            conf = float(raw[2]) if len(raw) == 3 else 1.0
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"frame {frame_no} keypoint {kp_no}: non-numeric {raw!r}") from exc
    else:
        raise ValueError(
            f"frame {frame_no} keypoint {kp_no}: expected [x, y] or "
            f"[x, y, confidence], got {raw!r}")
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(conf)):
        raise ValueError(f"frame {frame_no} keypoint {kp_no}: non-finite value")
    return (x, y, min(max(conf, 0.0), 1.0))


def parse_session(data, exercise_override: str | None = None) -> Session:
    """Validate decoded JSON into a Session. Raises ValueError on bad input."""
    if isinstance(data, list):
        data = {"frames": data}
    if not isinstance(data, dict) or "frames" not in data:
        raise ValueError("input must be a JSON object with a 'frames' list "
                         "(or a bare list of frames)")
    raw_frames = data["frames"]
    if not isinstance(raw_frames, list) or len(raw_frames) < 5:
        raise ValueError("session needs at least 5 frames to analyse")
    fps = float(data.get("fps", 30.0))
    if fps <= 0:
        raise ValueError("fps must be positive")
    exercise = (exercise_override or data.get("exercise") or "").lower()
    exercise = {"push-up": "pushup", "push_up": "pushup"}.get(exercise, exercise)
    if exercise not in ("squat", "pushup"):
        raise ValueError(f"exercise must be 'squat' or 'pushup', got {exercise!r} "
                         "(set it in the JSON or pass --exercise)")
    frames: list[Frame] = []
    for i, raw in enumerate(raw_frames):
        if not isinstance(raw, dict) or "keypoints" not in raw:
            raise ValueError(f"frame {i}: expected object with 'keypoints'")
        kps = raw["keypoints"]
        if not isinstance(kps, list) or len(kps) != 17:
            got = len(kps) if isinstance(kps, list) else type(kps).__name__
            raise ValueError(f"frame {i}: expected 17 COCO keypoints, got {got}")
        t = float(raw.get("t", i / fps))
        frames.append(Frame(t=t, keypoints=[
            _parse_keypoint(kp, i, j) for j, kp in enumerate(kps)]))
    for prev, cur in zip(frames, frames[1:]):
        if cur.t < prev.t:
            raise ValueError("frame timestamps must be non-decreasing")
    return Session(
        exercise=exercise, fps=fps, frames=frames,
        source=str(data.get("source", "unknown")),
        synthetic=bool(data.get("synthetic", False)),
        meta={k: v for k, v in data.items()
              if k not in ("frames", "exercise", "fps", "source", "synthetic")},
    )


def load_session(path: str | Path,
                 exercise_override: str | None = None) -> Session:
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON ({exc})") from exc
    return parse_session(data, exercise_override=exercise_override)
