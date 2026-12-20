#!/usr/bin/env python3
"""Regenerate the bundled demo: synthetic samples, reports, charts, CLI shot.

Sample data is synthetic and seeded (see poseform/sample.py), so every
number in outputs/measured.json reproduces exactly. Pillow is a
demo-only dependency; the poseform package itself is pure stdlib.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from poseform.analysis import CONFIG, analyse  # noqa: E402
from poseform.keypoints import load_session  # noqa: E402
from poseform.report import render_json, render_markdown  # noqa: E402
from poseform.sample import generate_samples  # noqa: E402

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
BG = (10, 15, 36)
PANEL = (16, 24, 52)
TEXT = (248, 250, 252)
MUTED = (148, 163, 184)
ACCENT = (45, 212, 191)       # teal
GOOD = (52, 211, 153)
WARN = (245, 158, 11)
BAD = (244, 63, 94)


def font(size: int, bold: bool = False, mono: bool = False):
    if mono:
        name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    else:
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONT_DIR / name), size)


def angle_chart(report, path: Path) -> None:
    """Smoothed knee angle over time with thresholds + rep markers."""
    w, h = 1600, 940
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.text((60, 44), "PoseForm AI — squat knee angle per frame",
           font=font(44, bold=True), fill=TEXT)
    d.text((60, 106),
           f"{report.rep_count} full + {report.partial_reps} partial reps · "
           f"mean form score {report.mean_score}/100 · {report.frames} "
           f"synthetic keypoint frames @ {report.fps:g} fps",
           font=font(27), fill=MUTED)
    left, right, top, bottom = 110, 1540, 200, 800
    d.rounded_rectangle([left, top, right, bottom], 14, fill=PANEL,
                        outline=(51, 65, 105), width=2)
    t_max = max(report.series_t) or 1.0
    a_lo, a_hi = 40.0, 190.0

    def x_of(t):
        return left + (right - left) * t / t_max

    def y_of(a):
        return bottom - (bottom - top) * (a - a_lo) / (a_hi - a_lo)

    cfg = CONFIG["squat"]
    for angle, label, color, dy in (
            (cfg["enter"], "descent starts 155°", MUTED, 6),
            (cfg["depth"], "full depth 105°", GOOD, -34),
            (cfg["exit"], "standing 162°", MUTED, -34)):
        y = y_of(angle)
        for x in range(left + 8, right - 8, 18):
            d.line([(x, y), (x + 10, y)], fill=color, width=2)
        d.text((left + 14, y + dy), label, font=font(22, bold=True),
               fill=color)
    for angle in (60, 90, 120, 150, 180):
        d.text((left - 62, y_of(angle) - 13), f"{angle}°",
               font=font(22), fill=MUTED)
    points = [(x_of(t), y_of(a)) for t, a in
              zip(report.series_t, report.series_angle)]
    d.line(points, fill=ACCENT, width=4)
    for rep in report.reps:
        x, y = x_of(rep.bottom_t), y_of(rep.min_angle)
        color = BAD if rep.partial else (WARN if rep.faults else GOOD)
        d.ellipse([x - 11, y - 11, x + 11, y + 11], fill=color,
                  outline=TEXT, width=2)
        label = f"R{rep.index} {rep.score:.0f}"
        d.text((x - d.textlength(label, font=font(21, bold=True)) / 2,
                y + 18), label, font=font(21, bold=True), fill=color)
    d.text((60, h - 58),
           "Mean left/right knee angle, 5-frame smoothing · markers = rep "
           "bottom + form score · synthetic seeded sample · pure stdlib",
           font=font(22), fill=MUTED)
    img.save(path)


def score_chart(report, path: Path) -> None:
    """Per-rep form score bars with fault labels (squat + push-up)."""
    w, h = 1600, 940
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.text((60, 44), "PoseForm AI — per-rep form scores",
           font=font(44, bold=True), fill=TEXT)
    d.text((60, 106),
           "Clean reps score 100 · designed faults (shallow, valgus, lean, "
           "tempo, hip sag) are caught and deducted",
           font=font(27), fill=MUTED)
    groups = [("SQUAT — 8 attempts", report)]
    y = 178
    for title, rep_report in groups:
        d.text((60, y), title, font=font(26, bold=True), fill=ACCENT)
        y += 52
        left, right = 300, 1330
        for rep in rep_report.reps:
            color = GOOD if rep.score >= 90 else WARN if rep.score >= 75 \
                else BAD
            d.text((60, y + 2), f"Rep {rep.index} · {rep.grade}",
                   font=font(25, bold=True), fill=TEXT)
            d.rounded_rectangle([left, y, right, y + 38], 9, fill=PANEL)
            bar_end = left + (right - left) * rep.score / 100.0
            d.rounded_rectangle([left, y, bar_end, y + 38], 9, fill=color)
            d.text((bar_end + 14, y + 3), f"{rep.score:.1f}",
                   font=font(25, bold=True), fill=TEXT)
            faults = ", ".join(rep.faults) if rep.faults else "clean"
            d.text((left, y + 42), faults, font=font(20), fill=MUTED)
            y += 78
    d.text((60, h - 58),
           "Score = 100 minus depth / valgus / trunk-lean / tempo / "
           "asymmetry deductions · synthetic seeded sample",
           font=font(22), fill=MUTED)
    img.save(path)


def cli_image(cli_text: str, path: Path) -> None:
    lines = cli_text.rstrip("\n").split("\n")
    fnt = font(25, mono=True)
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    text_w = max(probe.textlength(line, font=fnt) for line in lines)
    w = int(text_w) + 110
    line_h = 37
    h = 96 + line_h * len(lines) + 40
    img = Image.new("RGB", (w, h), (3, 6, 18))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([14, 14, w - 14, h - 14], 18, fill=(8, 12, 30),
                        outline=(51, 65, 105), width=2)
    for i, color in enumerate([(244, 63, 94), (245, 158, 11), (52, 211, 153)]):
        cx = 52 + i * 34
        d.ellipse([cx - 11, 38, cx + 11, 60], fill=color)
    d.text((170, 34), "poseform analyze — examples/squat_session.json",
           font=font(24, mono=True), fill=MUTED)
    y = 92
    for line in lines:
        color = TEXT
        if "- clean -" in line:
            color = (110, 231, 183)
        elif any(f in line for f in ("insufficient_depth", "knee_valgus",
                                     "excessive_trunk_lean",
                                     "tempo_too_fast")):
            color = (252, 211, 77)
        d.text((48, y), line, font=fnt, fill=color)
        y += line_h
    img.save(path)


def main() -> int:
    examples = ROOT / "examples"
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    squat_path, pushup_path = generate_samples(examples)

    start = time.perf_counter()
    squat = analyse(load_session(squat_path))
    pushup = analyse(load_session(pushup_path))
    runtime_ms = (time.perf_counter() - start) * 1000

    for report in (squat, pushup):
        (outputs / f"{report.exercise}_report.json").write_text(
            render_json(report), encoding="utf-8")
        (outputs / f"{report.exercise}_report.md").write_text(
            render_markdown(report), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "poseform", "analyze",
         "--input", "examples/squat_session.json", "--out-dir", "outputs"],
        cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    print(proc.stdout, end="")

    angle_chart(squat, outputs / "angle_chart.png")
    score_chart(squat, outputs / "rep_scores.png")
    cli_image(proc.stdout, outputs / "cli_output.png")

    def summary(r):
        return {
            "frames": r.frames, "duration_s": r.duration_s,
            "full_reps": r.rep_count, "partial_reps": r.partial_reps,
            "mean_score": r.mean_score, "best_score": r.best_score,
            "worst_score": r.worst_score, "mean_rom_deg": r.mean_rom_deg,
            "mean_tempo_s": r.mean_tempo_s, "verdict": r.verdict,
            "fault_counts": r.fault_counts,
            "per_rep": [{"rep": rep.index, "score": rep.score,
                         "grade": rep.grade,
                         "deepest_angle_deg": rep.min_angle,
                         "rom_deg": rep.rom_deg,
                         "duration_s": rep.duration_s,
                         "faults": rep.faults} for rep in r.reps],
        }

    measured = {
        "sample": "synthetic seeded keypoint sessions (poseform/sample.py): "
                  "8 designed squat attempts + 6 designed push-up attempts, "
                  "clean and faulty reps by design",
        "squat": summary(squat),
        "pushup": summary(pushup),
        "analysis_runtime_ms_both_sessions": round(runtime_ms, 1),
        "runtime_dependencies": 0,
    }
    (outputs / "measured.json").write_text(
        json.dumps(measured, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(measured, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
