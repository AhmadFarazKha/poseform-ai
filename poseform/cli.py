"""Command-line interface: ``poseform analyze`` and ``poseform sample``.

Exit codes: 0 = analysed (or sample written), 2 = input error.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .analysis import analyse
from .keypoints import load_session
from .report import render_json, render_markdown
from .sample import generate_samples


def _cmd_analyze(args: argparse.Namespace) -> int:
    try:
        session = load_session(args.input, exercise_override=args.exercise)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report = analyse(session)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{report.exercise}_report.json"
    md_path = out_dir / f"{report.exercise}_report.md"
    json_path.write_text(render_json(report), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    label = " (synthetic sample)" if report.synthetic else ""
    print(f"PoseForm AI - {report.exercise} session{label}")
    print(f"Frames: {report.frames} @ {report.fps:g} fps "
          f"({report.duration_s}s)  source: {report.source}")
    print(f"Reps: {report.rep_count} full + {report.partial_reps} partial"
          f"  mean score: {report.mean_score}/100  verdict: {report.verdict}")
    print(f"Mean ROM: {report.mean_rom_deg} deg  "
          f"mean tempo: {report.mean_tempo_s}s/rep")
    print()
    print(f"{'Rep':>3} {'Score':>6} {'Grade':>5} {'Deepest':>8} "
          f"{'ROM':>6} {'Down/Up':>10}  Faults")
    for rep in report.reps:
        faults = ", ".join(rep.faults) if rep.faults else "- clean -"
        print(f"{rep.index:>3} {rep.score:>6} {rep.grade:>5} "
              f"{rep.min_angle:>7.1f}d {rep.rom_deg:>5.1f}d "
              f"{rep.eccentric_s:>4.1f}/{rep.concentric_s:<4.1f}s  {faults}")
    if report.fault_counts:
        print()
        print("Faults: " + ", ".join(
            f"{k} x{v}" for k, v in sorted(report.fault_counts.items())))
    print()
    print(f"Wrote {json_path} and {md_path}")
    return 0


def _cmd_sample(args: argparse.Namespace) -> int:
    squat, pushup = generate_samples(args.out_dir)
    print(f"Wrote synthetic samples: {squat} and {pushup}")
    print("(Seeded parametric skeleton - labelled synthetic, no real person.)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="poseform",
        description="Exercise form analysis from COCO-17 pose keypoints: "
                    "joint angles, rep counting, form faults, per-rep scores.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_an = sub.add_parser("analyze", help="analyse a keypoint session JSON")
    p_an.add_argument("--input", required=True,
                      help="session JSON (COCO-17 keypoints per frame)")
    p_an.add_argument("--exercise", choices=["squat", "pushup"], default=None,
                      help="override the exercise named in the JSON")
    p_an.add_argument("--out-dir", default="outputs",
                      help="where to write <exercise>_report.json/.md")
    p_an.set_defaults(func=_cmd_analyze)
    p_sa = sub.add_parser("sample", help="regenerate the synthetic examples")
    p_sa.add_argument("--out-dir", default="examples")
    p_sa.set_defaults(func=_cmd_sample)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
