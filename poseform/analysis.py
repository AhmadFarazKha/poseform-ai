"""Rep counting (hysteresis state machine), form faults, per-rep scoring.

Primary signal: mean knee angle for squats, mean elbow angle for
push-ups. The state machine uses separate enter/exit thresholds
(hysteresis) so keypoint jitter near one threshold cannot double-count:

    TOP --angle < enter--> DESCENDING --angle < depth--> BOTTOM
    BOTTOM/DESCENDING --angle > exit--> rep closes, back to TOP

A descent that never reaches the depth threshold still closes as a
*partial* rep (counted separately, flagged ``insufficient_depth``) —
in a coaching tool, a shallow rep is feedback, not silence.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .angles import frame_angles, moving_average
from .keypoints import Session

# Per-exercise thresholds (degrees) and fault limits. Documented in README.
CONFIG = {
    "squat": {
        "primary": ("left_knee", "right_knee"),
        "enter": 155.0,      # start of descent
        "depth": 105.0,      # at/below this = full depth reached
        "exit": 162.0,       # back to standing, rep closes
        "good_depth": 95.0,  # at/below this earns full depth marks
        "min_rep_s": 1.2,    # faster than this = tempo fault
    },
    "pushup": {
        "primary": ("left_elbow", "right_elbow"),
        "enter": 150.0,
        "depth": 100.0,
        "exit": 158.0,
        "good_depth": 90.0,
        "min_rep_s": 0.85,
    },
}
VALGUS_RATIO_MIN = 0.80      # knee/ankle separation ratio floor (squat)
TRUNK_LEAN_MAX = 45.0        # degrees from vertical (squat)
BODY_LINE_MIN = 160.0        # shoulder-hip-ankle angle floor (push-up)
ASYMMETRY_MAX = 20.0         # left/right primary-angle gap at bottom


@dataclass
class Rep:
    index: int
    start_t: float
    bottom_t: float
    end_t: float
    min_angle: float          # deepest primary angle (mean of sides)
    max_angle: float
    rom_deg: float            # range of motion = max - min
    duration_s: float
    eccentric_s: float        # descent time (start -> bottom)
    concentric_s: float       # ascent time (bottom -> end)
    partial: bool
    faults: list[str] = field(default_factory=list)
    score: float = 100.0
    metrics: dict = field(default_factory=dict)

    @property
    def grade(self) -> str:
        return ("A" if self.score >= 90 else "B" if self.score >= 75
                else "C" if self.score >= 60 else "D")


@dataclass
class SessionReport:
    exercise: str
    fps: float
    frames: int
    duration_s: float
    source: str
    synthetic: bool
    mean_confidence: float
    reps: list[Rep]
    partial_reps: int
    fault_counts: dict[str, int]
    mean_score: float
    best_score: float
    worst_score: float
    mean_rom_deg: float
    mean_tempo_s: float
    verdict: str
    # Smoothed primary-angle series + timestamps, for charts/JSON export.
    series_t: list[float] = field(default_factory=list)
    series_angle: list[float] = field(default_factory=list)
    series_trunk_lean: list[float] = field(default_factory=list)

    @property
    def rep_count(self) -> int:
        return len(self.reps) - self.partial_reps


def _clamp01(v: float) -> float:
    return min(1.0, max(0.0, v))


def _score_rep(exercise: str, rep: Rep) -> tuple[float, list[str]]:
    """Deterministic 0-100 score: start at 100, deduct per fault severity."""
    cfg = CONFIG[exercise]
    m = rep.metrics
    faults: list[str] = []
    score = 100.0
    # Depth: full marks at good_depth, zero depth marks (of 30) at enter.
    depth_frac = _clamp01((cfg["enter"] - rep.min_angle)
                          / (cfg["enter"] - cfg["good_depth"]))
    score -= 35.0 * (1.0 - depth_frac)
    if rep.partial or rep.min_angle > cfg["depth"]:
        faults.append("insufficient_depth")
    if exercise == "squat":
        valgus = m["min_valgus_ratio"]
        if valgus < VALGUS_RATIO_MIN:
            faults.append("knee_valgus")
            score -= 20.0 * _clamp01((VALGUS_RATIO_MIN - valgus) / 0.40)
        lean = m["max_trunk_lean"]
        if lean > TRUNK_LEAN_MAX:
            faults.append("excessive_trunk_lean")
            score -= 20.0 * _clamp01((lean - TRUNK_LEAN_MAX) / 25.0)
    else:
        line = m["min_body_line"]
        if line < BODY_LINE_MIN:
            faults.append("hip_sag")
            score -= 20.0 * _clamp01((BODY_LINE_MIN - line) / 15.0)
    if rep.duration_s < cfg["min_rep_s"]:
        faults.append("tempo_too_fast")
        score -= 25.0 * _clamp01((cfg["min_rep_s"] - rep.duration_s)
                                 / (0.6 * cfg["min_rep_s"]))
    asym = m["asymmetry_deg"]
    if asym > ASYMMETRY_MAX:
        faults.append("left_right_asymmetry")
        score -= 15.0 * _clamp01((asym - ASYMMETRY_MAX) / 20.0)
    return round(max(0.0, score), 1), faults


def analyse(session: Session, smooth_window: int = 5) -> SessionReport:
    cfg = CONFIG[session.exercise]
    left_key, right_key = cfg["primary"]
    per_frame = [frame_angles(f) for f in session.frames]
    times = [f.t for f in session.frames]
    primary_raw = [(a[left_key] + a[right_key]) / 2.0 for a in per_frame]
    primary = moving_average(primary_raw, smooth_window)
    trunk = moving_average([a["trunk_lean"] for a in per_frame], smooth_window)

    reps: list[Rep] = []
    state = "top"
    start_i = bottom_i = 0
    reached_depth = False
    for i, angle in enumerate(primary):
        if state == "top":
            if angle < cfg["enter"]:
                state, start_i, bottom_i = "down", i, i
                reached_depth = angle <= cfg["depth"]
        else:  # descending / bottom / ascending, until exit threshold
            if angle < primary[bottom_i]:
                bottom_i = i
            if angle <= cfg["depth"]:
                reached_depth = True
            if angle > cfg["exit"]:
                reps.append(_close_rep(
                    len(reps) + 1, session.exercise, times, primary,
                    per_frame, left_key, right_key,
                    start_i, bottom_i, i, partial=not reached_depth))
                state = "top"
    # A session ending mid-rep: close it as partial so it is not lost.
    if state == "down" and len(primary) - start_i >= 3:
        reps.append(_close_rep(
            len(reps) + 1, session.exercise, times, primary, per_frame,
            left_key, right_key, start_i, bottom_i, len(primary) - 1,
            partial=not reached_depth))

    fault_counts: dict[str, int] = {}
    for rep in reps:
        for fault in rep.faults:
            fault_counts[fault] = fault_counts.get(fault, 0) + 1
    scores = [r.score for r in reps]
    mean_score = round(sum(scores) / len(scores), 1) if scores else 0.0
    verdict = ("EXCELLENT" if mean_score >= 90 else "GOOD" if mean_score >= 75
               else "FAIR" if mean_score >= 60 else "NEEDS WORK"
               if reps else "NO REPS DETECTED")
    return SessionReport(
        exercise=session.exercise, fps=session.fps,
        frames=len(session.frames), duration_s=round(session.duration_s, 2),
        source=session.source, synthetic=session.synthetic,
        mean_confidence=round(session.mean_confidence(), 3),
        reps=reps, partial_reps=sum(1 for r in reps if r.partial),
        fault_counts=fault_counts, mean_score=mean_score,
        best_score=max(scores) if scores else 0.0,
        worst_score=min(scores) if scores else 0.0,
        mean_rom_deg=round(sum(r.rom_deg for r in reps) / len(reps), 1)
        if reps else 0.0,
        mean_tempo_s=round(sum(r.duration_s for r in reps) / len(reps), 2)
        if reps else 0.0,
        verdict=verdict, series_t=times, series_angle=primary,
        series_trunk_lean=trunk,
    )


def _close_rep(index, exercise, times, primary, per_frame, left_key,
               right_key, start_i, bottom_i, end_i, partial) -> Rep:
    window = per_frame[start_i:end_i + 1]
    # Asymmetry is judged at the bottom frame, where load is highest.
    bottom = per_frame[bottom_i]
    rep = Rep(
        index=index,
        start_t=round(times[start_i], 2),
        bottom_t=round(times[bottom_i], 2),
        end_t=round(times[end_i], 2),
        min_angle=round(primary[bottom_i], 1),
        max_angle=round(max(primary[start_i:end_i + 1]), 1),
        rom_deg=round(max(primary[start_i:end_i + 1]) - primary[bottom_i], 1),
        duration_s=round(times[end_i] - times[start_i], 2),
        eccentric_s=round(times[bottom_i] - times[start_i], 2),
        concentric_s=round(times[end_i] - times[bottom_i], 2),
        partial=partial,
        metrics={
            "min_valgus_ratio": round(
                min(a["knee_valgus_ratio"] for a in window), 3),
            "max_trunk_lean": round(
                max(a["trunk_lean"] for a in window), 1),
            "min_body_line": round(min(
                min(a["left_body_line"], a["right_body_line"])
                for a in window), 1),
            "asymmetry_deg": round(
                abs(bottom[left_key] - bottom[right_key]), 1),
            "min_left_angle": round(min(a[left_key] for a in window), 1),
            "min_right_angle": round(min(a[right_key] for a in window), 1),
        },
    )
    rep.score, rep.faults = _score_rep(exercise, rep)
    return rep
