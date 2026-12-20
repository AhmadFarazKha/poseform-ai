# PoseForm AI — pushup session report

- **Verdict:** EXCELLENT (mean form score 90.9/100, best 100.0, worst 72.1)
- **Reps:** 5 full + 1 partial of 6 attempts
- **Mean range of motion:** 69.5 deg (elbow angle) · **mean tempo:** 1.23s/rep
- **Input:** 602 frames at 30 fps (20.03s), source: poseform synthetic sample generator (seeded) — **synthetic sample data**
- **Mean keypoint confidence:** 0.96

| Rep | Score | Grade | Deepest angle | ROM | Tempo (down/up) | Faults |
|---:|---:|:---:|---:|---:|---|---|
| 1 | 100.0 | A | 82.0 deg | 79.7 deg | 0.6s / 0.83s | — clean — |
| 2 | 100.0 | A | 84.6 deg | 77.2 deg | 0.67s / 0.83s | — clean — |
| 3 | 72.1 | C | 137.8 deg | 22.5 deg | 0.4s / 0.5s | insufficient_depth |
| 4 | 84.3 | B | 81.8 deg | 79.7 deg | 0.73s / 0.7s | hip_sag |
| 5 | 89.2 | B | 87.6 deg | 78.0 deg | 0.37s / 0.27s | tempo_too_fast |
| 6 | 100.0 | A | 81.9 deg | 79.6 deg | 0.8s / 0.7s | — clean — |

## Fault summary

- **insufficient_depth** x1 — Go deeper: aim for the full-depth angle before driving back up.
- **hip_sag** x1 — Hips sagged below the shoulder-ankle line: squeeze glutes and brace.
- **tempo_too_fast** x1 — Rep was rushed: control the descent (about 1s+ down).

> PoseForm analyses COCO-17 keypoints produced upstream by a pose estimator (e.g. YOLO-Pose / MediaPipe); it does not run a pose model itself. 2D angles are camera-view dependent — see README limitations. Not medical advice.
