# PoseForm AI — squat session report

- **Verdict:** EXCELLENT (mean form score 91.9/100, best 100.0, worst 80.0)
- **Reps:** 7 full + 1 partial of 8 attempts
- **Mean range of motion:** 89.8 deg (knee angle) · **mean tempo:** 1.6s/rep
- **Input:** 857 frames at 30 fps (28.53s), source: poseform synthetic sample generator (seeded) — **synthetic sample data**
- **Mean keypoint confidence:** 0.97

| Rep | Score | Grade | Deepest angle | ROM | Tempo (down/up) | Faults |
|---:|---:|:---:|---:|---:|---|---|
| 1 | 100.0 | A | 67.7 deg | 97.4 deg | 0.93s / 0.83s | — clean — |
| 2 | 100.0 | A | 70.0 deg | 94.9 deg | 0.97s / 0.87s | — clean — |
| 3 | 84.5 | B | 121.6 deg | 42.1 deg | 0.53s / 0.8s | insufficient_depth |
| 4 | 80.0 | B | 68.5 deg | 95.8 deg | 0.93s / 0.87s | knee_valgus |
| 5 | 100.0 | A | 69.2 deg | 95.5 deg | 0.77s / 1.0s | — clean — |
| 6 | 85.9 | B | 67.7 deg | 98.4 deg | 0.73s / 0.9s | excessive_trunk_lean |
| 7 | 85.1 | B | 71.7 deg | 98.1 deg | 0.43s / 0.33s | tempo_too_fast |
| 8 | 100.0 | A | 67.9 deg | 95.9 deg | 1.03s / 0.9s | — clean — |

## Fault summary

- **insufficient_depth** x1 — Go deeper: aim for the full-depth angle before driving back up.
- **knee_valgus** x1 — Knees caved inward: push knees out in line with toes.
- **excessive_trunk_lean** x1 — Trunk leaned too far: brace the core and keep the chest up.
- **tempo_too_fast** x1 — Rep was rushed: control the descent (about 1s+ down).

> PoseForm analyses COCO-17 keypoints produced upstream by a pose estimator (e.g. YOLO-Pose / MediaPipe); it does not run a pose model itself. 2D angles are camera-view dependent — see README limitations. Not medical advice.
