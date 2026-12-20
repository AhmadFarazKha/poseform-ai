"""Seeded synthetic keypoint sessions (labelled synthetic everywhere).

No camera, no real person: a parametric 2D skeleton is driven through
designed reps — clean reps plus one shallow, one knee-valgus, one
excessive-lean and one too-fast squat; clean, shallow, hip-sag and fast
push-ups — so the analyser's ground truth is known and every number in
the README reproduces exactly. Real use swaps this file for keypoints
exported by YOLO-Pose / MediaPipe upstream; the analyser is identical.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

FPS = 30


def _smoothstep(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


def _depth_profile(reps: list[dict]) -> list[tuple[float, dict]]:
    """(depth 0..1, rep-spec) per frame: rest, descend, hold, ascend, rest."""
    frames: list[tuple[float, dict]] = []
    for spec in reps:
        phases = [(0.7, 0.0, 0.0),                       # rest at top
                  (spec["down_s"], 0.0, spec["depth"]),  # eccentric
                  (0.25, spec["depth"], spec["depth"]),  # hold
                  (spec["up_s"], spec["depth"], 0.0),    # concentric
                  (0.7, 0.0, 0.0)]                       # rest
        for dur, d0, d1 in phases:
            n = max(1, round(dur * FPS))
            for k in range(n):
                frames.append((d0 + (d1 - d0) * _smoothstep(k / n), spec))
    return frames


def _squat_keypoints(d: float, spec: dict) -> list[list[float]]:
    """Front-ish 2D skeleton; d = squat depth 0 (standing) .. 1 (deep)."""
    valgus = spec.get("valgus", 0.0) * d          # knees cave inward
    lean_deg = 8.0 + (30.0 + spec.get("extra_lean", 0.0)) * d
    hip_y = 0.52 + 0.20 * d
    hip_cx = 0.50 - 0.13 * d
    knee_y = 0.70 + 0.06 * d
    knee_fwd = 0.10 * d
    pts: dict[str, tuple[float, float]] = {}
    for side, sgn in (("left", -1), ("right", +1)):
        ankle = (0.50 + sgn * 0.055, 0.92)
        knee = (0.50 + sgn * (0.055 - valgus) + knee_fwd, knee_y)
        hip = (hip_cx + sgn * 0.045, hip_y)
        pts[f"{side}_ankle"], pts[f"{side}_knee"], pts[f"{side}_hip"] = \
            ankle, knee, hip
    lean = math.radians(lean_deg)
    shoulder_c = (hip_cx + math.sin(lean) * 0.24, hip_y - math.cos(lean) * 0.24)
    for side, sgn in (("left", -1), ("right", +1)):
        shoulder = (shoulder_c[0] + sgn * 0.075, shoulder_c[1])
        elbow = (shoulder[0] + 0.05 + 0.10 * d, shoulder[1] + 0.13)
        wrist = (elbow[0] + 0.10 * d, elbow[1] + 0.10 - 0.08 * d)
        pts[f"{side}_shoulder"] = shoulder
        pts[f"{side}_elbow"], pts[f"{side}_wrist"] = elbow, wrist
    nose = (shoulder_c[0] + math.sin(lean) * 0.10,
            shoulder_c[1] - math.cos(lean) * 0.10)
    pts["nose"] = nose
    pts["left_eye"] = (nose[0] - 0.015, nose[1] - 0.01)
    pts["right_eye"] = (nose[0] + 0.015, nose[1] - 0.01)
    pts["left_ear"] = (nose[0] - 0.03, nose[1])
    pts["right_ear"] = (nose[0] + 0.03, nose[1])
    order = ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
             "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
             "left_wrist", "right_wrist", "left_hip", "right_hip",
             "left_knee", "right_knee", "left_ankle", "right_ankle"]
    return [[round(pts[name][0], 4), round(pts[name][1], 4), 0.97]
            for name in order]


def _pushup_keypoints(d: float, spec: dict) -> list[list[float]]:
    """Side-ish 2D skeleton; d = 0 (arms locked) .. 1 (chest down)."""
    sag = spec.get("sag", 0.0) * d                # hips drop below the line
    shoulder_c = (0.74 - 0.03 * d, 0.48 + 0.19 * d)
    hip_c = (0.45, 0.60 + 0.07 * d + sag)
    ankle_c = (0.14, 0.74)
    pts: dict[str, tuple[float, float]] = {}
    for side, sgn in (("left", -1), ("right", +1)):
        off = sgn * 0.012                          # slight side separation
        shoulder = (shoulder_c[0], shoulder_c[1] + off)
        wrist = (0.78, 0.86 + off)
        elbow = (0.765 - 0.135 * d, 0.67 + 0.11 * d + off)
        pts[f"{side}_shoulder"] = shoulder
        pts[f"{side}_elbow"], pts[f"{side}_wrist"] = elbow, wrist
        pts[f"{side}_hip"] = (hip_c[0], hip_c[1] + off)
        pts[f"{side}_knee"] = (0.30, 0.675 + 0.035 * d + sag * 0.6 + off)
        pts[f"{side}_ankle"] = (ankle_c[0], ankle_c[1] + off)
    nose = (shoulder_c[0] + 0.09, shoulder_c[1] - 0.03)
    pts["nose"] = nose
    pts["left_eye"] = (nose[0] - 0.01, nose[1] - 0.012)
    pts["right_eye"] = (nose[0] + 0.01, nose[1] - 0.012)
    pts["left_ear"] = (nose[0] - 0.025, nose[1])
    pts["right_ear"] = (nose[0] + 0.025, nose[1])
    order = ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
             "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
             "left_wrist", "right_wrist", "left_hip", "right_hip",
             "left_knee", "right_knee", "left_ankle", "right_ankle"]
    return [[round(pts[name][0], 4), round(pts[name][1], 4), 0.96]
            for name in order]


SQUAT_REPS = [
    {"depth": 1.00, "down_s": 1.1, "up_s": 1.0},                    # clean
    {"depth": 0.97, "down_s": 1.2, "up_s": 1.0},                    # clean
    {"depth": 0.48, "down_s": 1.0, "up_s": 0.9},                    # shallow
    {"depth": 1.00, "down_s": 1.1, "up_s": 1.0, "valgus": 0.035},   # valgus
    {"depth": 0.98, "down_s": 1.1, "up_s": 1.0},                    # clean
    {"depth": 1.00, "down_s": 1.0, "up_s": 0.9, "extra_lean": 24},  # lean
    {"depth": 0.95, "down_s": 0.35, "up_s": 0.3},                   # too fast
    {"depth": 1.00, "down_s": 1.2, "up_s": 1.1},                    # clean
]
PUSHUP_REPS = [
    {"depth": 1.00, "down_s": 1.0, "up_s": 0.9},                    # clean
    {"depth": 0.98, "down_s": 1.1, "up_s": 0.9},                    # clean
    {"depth": 0.50, "down_s": 0.9, "up_s": 0.8},                    # shallow
    {"depth": 1.00, "down_s": 1.0, "up_s": 0.9, "sag": 0.11},       # hip sag
    {"depth": 0.95, "down_s": 0.3, "up_s": 0.25},                   # too fast
    {"depth": 1.00, "down_s": 1.0, "up_s": 1.0},                    # clean
]


def _build(exercise: str, reps: list[dict], builder, seed: int) -> dict:
    rng = random.Random(seed)
    frames = []
    for i, (d, spec) in enumerate(_depth_profile(reps)):
        kps = builder(d, spec)
        noisy = [[round(x + rng.gauss(0, 0.0012), 4),
                  round(y + rng.gauss(0, 0.0012), 4),
                  round(min(0.99, c + rng.gauss(0, 0.01)), 3)]
                 for x, y, c in kps]
        frames.append({"t": round(i / FPS, 3), "keypoints": noisy})
    return {
        "exercise": exercise, "fps": FPS,
        "source": "poseform synthetic sample generator (seeded)",
        "synthetic": True,
        "note": "SYNTHETIC keypoints from a parametric skeleton - no real "
                "person, no camera. Designed faults are documented in "
                "examples/README.md.",
        "frames": frames,
    }


def generate_samples(out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    squat = out / "squat_session.json"
    pushup = out / "pushup_session.json"
    squat.write_text(json.dumps(
        _build("squat", SQUAT_REPS, _squat_keypoints, seed=20261219),
        indent=1) + "\n", encoding="utf-8")
    pushup.write_text(json.dumps(
        _build("pushup", PUSHUP_REPS, _pushup_keypoints, seed=20261220),
        indent=1) + "\n", encoding="utf-8")
    return squat, pushup
