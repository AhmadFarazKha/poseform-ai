"""JSON + Markdown session reports."""
from __future__ import annotations

import json
from dataclasses import asdict

from .analysis import SessionReport

FAULT_ADVICE = {
    "insufficient_depth": "Go deeper: aim for the full-depth angle before "
                          "driving back up.",
    "knee_valgus": "Knees caved inward: push knees out in line with toes.",
    "excessive_trunk_lean": "Trunk leaned too far: brace the core and keep "
                            "the chest up.",
    "hip_sag": "Hips sagged below the shoulder-ankle line: squeeze glutes "
               "and brace.",
    "tempo_too_fast": "Rep was rushed: control the descent (about 1s+ down).",
    "left_right_asymmetry": "Left/right sides loaded unevenly at the bottom.",
}


def report_dict(report: SessionReport) -> dict:
    data = asdict(report)
    # Keep the angle series in JSON (charting / downstream use), rounded.
    data["series_t"] = [round(t, 3) for t in report.series_t]
    data["series_angle"] = [round(a, 1) for a in report.series_angle]
    data["series_trunk_lean"] = [round(a, 1) for a in report.series_trunk_lean]
    for rep_dict, rep in zip(data["reps"], report.reps):
        rep_dict["grade"] = rep.grade
        rep_dict["advice"] = [FAULT_ADVICE[f] for f in rep.faults]
    data["rep_count"] = report.rep_count
    data["total_attempts"] = len(report.reps)
    return data


def render_json(report: SessionReport) -> str:
    return json.dumps(report_dict(report), indent=2) + "\n"


def render_markdown(report: SessionReport) -> str:
    primary = "knee" if report.exercise == "squat" else "elbow"
    lines = [
        f"# PoseForm AI — {report.exercise} session report",
        "",
        f"- **Verdict:** {report.verdict} (mean form score "
        f"{report.mean_score}/100, best {report.best_score}, "
        f"worst {report.worst_score})",
        f"- **Reps:** {report.rep_count} full + {report.partial_reps} partial "
        f"of {len(report.reps)} attempts",
        f"- **Mean range of motion:** {report.mean_rom_deg} deg "
        f"({primary} angle) · **mean tempo:** {report.mean_tempo_s}s/rep",
        f"- **Input:** {report.frames} frames at {report.fps:g} fps "
        f"({report.duration_s}s), source: {report.source}"
        + (" — **synthetic sample data**" if report.synthetic else ""),
        f"- **Mean keypoint confidence:** {report.mean_confidence}",
        "",
        "| Rep | Score | Grade | Deepest angle | ROM | Tempo (down/up) | Faults |",
        "|---:|---:|:---:|---:|---:|---|---|",
    ]
    for rep in report.reps:
        faults = ", ".join(rep.faults) if rep.faults else "— clean —"
        lines.append(
            f"| {rep.index} | {rep.score} | {rep.grade} | "
            f"{rep.min_angle} deg | {rep.rom_deg} deg | "
            f"{rep.eccentric_s}s / {rep.concentric_s}s | {faults} |")
    lines += ["", "## Fault summary", ""]
    if report.fault_counts:
        for fault, count in sorted(report.fault_counts.items(),
                                   key=lambda kv: -kv[1]):
            lines.append(f"- **{fault}** x{count} — {FAULT_ADVICE[fault]}")
    else:
        lines.append("- No form faults detected. Clean session.")
    lines += [
        "",
        "> PoseForm analyses COCO-17 keypoints produced upstream by a pose "
        "estimator (e.g. YOLO-Pose / MediaPipe); it does not run a pose "
        "model itself. 2D angles are camera-view dependent — see README "
        "limitations. Not medical advice.",
        "",
    ]
    return "\n".join(lines)
