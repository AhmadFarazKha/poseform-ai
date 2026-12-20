"""PoseForm AI - exercise form analysis from COCO-17 pose keypoints.

Consumes keypoint sequences produced upstream by a pose estimator
(YOLO-Pose, MediaPipe Pose, ...): joint angles per frame, rep counting
via a hysteresis state machine (squat + push-up), form-fault detection,
per-rep scoring, and JSON/Markdown session reports. Pure Python stdlib.
"""
from .analysis import CONFIG, Rep, SessionReport, analyse
from .angles import frame_angles, joint_angle
from .keypoints import KEYPOINT_NAMES, Frame, Session, load_session, parse_session
from .report import render_json, render_markdown

__version__ = "1.0.0"
__all__ = [
    "CONFIG", "KEYPOINT_NAMES", "Frame", "Rep", "Session", "SessionReport",
    "analyse", "frame_angles", "joint_angle", "load_session",
    "parse_session", "render_json", "render_markdown", "__version__",
]
