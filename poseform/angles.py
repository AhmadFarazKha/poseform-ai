"""Joint-angle geometry from 2D keypoints (pure ``math``, no numpy).

Angles are the interior angle at the middle joint, in degrees: a straight
limb reads ~180, a deep squat knee reads ~70-90. Trunk lean is the angle
of the hip-midpoint -> shoulder-midpoint segment away from vertical.
The knee-valgus proxy is knee separation divided by ankle separation
(frontal-view assumption): knees caving inward drive the ratio below 1.
"""
from __future__ import annotations

import math

from .keypoints import Frame

Point = tuple[float, float]


def joint_angle(a: Point, b: Point, c: Point) -> float:
    """Interior angle at vertex ``b`` formed by a-b-c, in degrees [0, 180]."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 == 0.0 or n2 == 0.0:
        return 180.0  # degenerate segment: treat as straight, never crash
    cosang = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    return math.degrees(math.acos(min(1.0, max(-1.0, cosang))))


def midpoint(a: Point, b: Point) -> Point:
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def segment_angle_from_vertical(top: Point, bottom: Point) -> float:
    """Angle (degrees) of bottom->top away from straight up.

    Image coordinates: y grows downward, so 'up' is -y.
    """
    dx = top[0] - bottom[0]
    dy = top[1] - bottom[1]
    if dx == 0.0 and dy == 0.0:
        return 0.0
    return math.degrees(math.atan2(abs(dx), -dy)) if dy < 0 else \
        180.0 - math.degrees(math.atan2(abs(dx), dy))


def frame_angles(frame: Frame) -> dict[str, float]:
    """All per-frame form signals PoseForm tracks."""
    p = frame.point
    hip_mid = midpoint(p("left_hip"), p("right_hip"))
    shoulder_mid = midpoint(p("left_shoulder"), p("right_shoulder"))
    ankle_sep = distance(p("left_ankle"), p("right_ankle"))
    knee_sep = distance(p("left_knee"), p("right_knee"))
    return {
        "left_knee": joint_angle(p("left_hip"), p("left_knee"), p("left_ankle")),
        "right_knee": joint_angle(p("right_hip"), p("right_knee"), p("right_ankle")),
        "left_hip": joint_angle(p("left_shoulder"), p("left_hip"), p("left_knee")),
        "right_hip": joint_angle(p("right_shoulder"), p("right_hip"), p("right_knee")),
        "left_elbow": joint_angle(p("left_shoulder"), p("left_elbow"), p("left_wrist")),
        "right_elbow": joint_angle(p("right_shoulder"), p("right_elbow"), p("right_wrist")),
        "left_shoulder": joint_angle(p("left_elbow"), p("left_shoulder"), p("left_hip")),
        "right_shoulder": joint_angle(p("right_elbow"), p("right_shoulder"), p("right_hip")),
        # Body line for push-ups: shoulder-hip-ankle, 180 = straight plank.
        "left_body_line": joint_angle(p("left_shoulder"), p("left_hip"), p("left_ankle")),
        "right_body_line": joint_angle(p("right_shoulder"), p("right_hip"), p("right_ankle")),
        "trunk_lean": segment_angle_from_vertical(shoulder_mid, hip_mid),
        # <1 means knees closer together than ankles (valgus proxy).
        "knee_valgus_ratio": (knee_sep / ankle_sep) if ankle_sep > 1e-9 else 1.0,
    }


def moving_average(values: list[float], window: int = 5) -> list[float]:
    """Centred moving average; window shrinks at the edges."""
    if window <= 1 or len(values) < 3:
        return list(values)
    half = window // 2
    out = []
    for i in range(len(values)):
        lo = max(0, i - half)
        hi = min(len(values), i + half + 1)
        out.append(sum(values[lo:hi]) / (hi - lo))
    return out
