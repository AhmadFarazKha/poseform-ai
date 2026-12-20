# PoseForm AI

**Exercise form analysis from pose keypoints** — pure Python standard library, zero runtime dependencies, Python 3.10+.

PoseForm AI consumes a COCO-17 pose-keypoint sequence (the output format of YOLO-Pose, MediaPipe Pose, RTMPose and friends) and turns it into coaching-grade form feedback: joint angles per frame, rep counting via a hysteresis state machine, form-fault detection (insufficient depth, knee-valgus proxy, excessive trunk lean, hip sag, rushed tempo, left/right asymmetry), a 0–100 score and A–D grade per rep, and JSON + Markdown session reports with plain-language advice per fault. Two exercises ship today: **squat** and **push-up**.

> **Honest scope:** PoseForm does **not** run a pose estimator and never sees a camera or a video. The pose model runs *upstream*; PoseForm is the analysis layer on top of its keypoints. The bundled example sessions are synthetic, seeded keypoints from a parametric skeleton, labelled as such everywhere they appear — no real person was recorded.

> Built by **Ahmad Faraz Khan**, Senior Full-Stack AI Engineer, based in Islamabad, Pakistan, working with teams in Rawalpindi, across Pakistan, and remote worldwide.

![Squat knee angle per frame with rep markers](outputs/angle_chart.png)

![Per-rep form scores](outputs/rep_scores.png)

![CLI output](outputs/cli_output.png)

## The problem

Every fitness app demo draws a skeleton on a video and stops there. The hard, useful part is what happens *after* the keypoints: Was that rep deep enough? Did the knees cave in? Was the descent controlled or dropped? Counting reps reliably from noisy keypoints — without double-counting when the angle jitters around a threshold — and scoring form consistently is a signal-processing and product problem, not a model problem. PoseForm is that missing layer, implemented transparently so every threshold and deduction can be read, tested and tuned.

- **Hysteresis rep counting** — separate enter/depth/exit angle thresholds, so jitter near one threshold cannot double-count a rep; a descent that never reaches depth still closes as a *partial* rep with feedback instead of vanishing.
- **Faults, not just counts** — depth, knee-valgus proxy (knee vs ankle separation), trunk lean from vertical, push-up hip sag (shoulder–hip–ankle body line), tempo, and left/right asymmetry at the bottom of the rep.
- **Deterministic, auditable scoring** — every rep starts at 100 and loses documented points per fault severity. No black box; the same keypoints always produce the same score.
- **Estimator-agnostic** — anything that emits COCO-17 keypoints per frame plugs in: YOLO-Pose, MediaPipe Pose, RTMPose, a phone app, a recorded session file. Normalised or pixel coordinates both work (angles are scale-invariant).
- **Zero dependencies** — the geometry is `math.acos` and a moving average. It runs anywhere Python runs, including inside an edge device next to the camera.

## Features

| Area | What it does |
|---|---|
| Input | JSON session: `exercise`, `fps`, `frames[]` of 17 COCO keypoints `[x, y, confidence]` (dict form and bare frame lists also accepted); strict validation with clear errors |
| Joint angles | Knee, hip, elbow, shoulder (both sides), trunk lean from vertical, push-up body line, knee-valgus ratio — per frame, 5-frame smoothing on the primary signal |
| Rep counting | Hysteresis state machine on mean knee (squat) / elbow (push-up) angle; full vs partial reps; eccentric/concentric tempo split |
| Fault detection | `insufficient_depth`, `knee_valgus`, `excessive_trunk_lean`, `hip_sag`, `tempo_too_fast`, `left_right_asymmetry` |
| Scoring | 0–100 per rep from documented deductions (depth up to 35, valgus/lean/sag up to 20, tempo up to 25, asymmetry up to 15), A–D grades, session verdict |
| Reports | `<exercise>_report.json` (per-rep metrics, fault advice, full angle series) + `<exercise>_report.md` (table + fault summary) |
| CLI | `poseform analyze` and `poseform sample`; exit 0 analysed, 2 input error |
| Demo | Seeded synthetic squat + push-up sessions with designed clean/faulty reps, angle chart, score chart, CLI screenshot, measured numbers |

### Thresholds (degrees)

| Signal | Squat (knee) | Push-up (elbow) |
|---|---:|---:|
| Descent starts below | 155 | 150 |
| Full depth at or below | 105 | 100 |
| Rep closes above | 162 | 158 |
| Full depth marks at or below | 95 | 90 |
| Tempo fault below | 1.2 s/rep | 0.85 s/rep |

Fault limits: knee-valgus ratio < 0.80, trunk lean > 45°, body line < 160°, left/right asymmetry > 20°.

## Architecture

```mermaid
flowchart TD
    A["Pose estimator upstream<br/>YOLO-Pose · MediaPipe · RTMPose"] --> B["COCO-17 keypoints JSON<br/>17 x [x, y, confidence] per frame"]
    B --> C["Validation<br/>shape · finite · timestamps"]
    C --> D["Joint angles per frame<br/>knee · hip · elbow · trunk lean<br/>valgus ratio · body line"]
    D --> E["Smoothing + hysteresis<br/>rep state machine<br/>full / partial reps"]
    E --> F["Fault detection + scoring<br/>depth · valgus · lean · sag<br/>tempo · asymmetry → 0-100"]
    F --> G["session_report.json"]
    F --> H["session_report.md"]
    F --> I["Charts: angle series<br/>per-rep scores"]
```

## Measured results (bundled synthetic samples)

Samples: seeded synthetic keypoints generated by `poseform/sample.py` — a parametric skeleton driven through designed reps (clean reps plus one shallow, one knee-valgus, one excessive-lean and one too-fast squat; clean, shallow, hip-sag and fast push-ups — see `examples/README.md`). Numbers below are from `outputs/measured.json`, produced by `scripts/run_demo.py`, and reproduce exactly because the samples are seeded.

**Squat — 857 frames @ 30 fps (28.53 s), 7 full + 1 partial reps, mean score 91.9/100, verdict EXCELLENT**

| Rep | Score | Grade | Deepest knee angle | ROM | Faults |
|---:|---:|:---:|---:|---:|---|
| 1 | 100.0 | A | 67.7° | 97.4° | — clean — |
| 2 | 100.0 | A | 70.0° | 94.9° | — clean — |
| 3 | 84.5 | B | 121.6° | 42.1° | insufficient_depth (partial) |
| 4 | 80.0 | B | 68.5° | 95.8° | knee_valgus |
| 5 | 100.0 | A | 69.2° | 95.5° | — clean — |
| 6 | 85.9 | B | 67.7° | 98.4° | excessive_trunk_lean |
| 7 | 85.1 | B | 71.7° | 98.1° | tempo_too_fast |
| 8 | 100.0 | A | 67.9° | 95.9° | — clean — |

**Push-up — 602 frames @ 30 fps (20.03 s), 5 full + 1 partial reps, mean score 90.9/100**

| Rep | Score | Grade | Deepest elbow angle | ROM | Faults |
|---:|---:|:---:|---:|---:|---|
| 1 | 100.0 | A | 82.0° | 79.7° | — clean — |
| 2 | 100.0 | A | 84.6° | 77.2° | — clean — |
| 3 | 72.1 | C | 137.8° | 22.5° | insufficient_depth (partial) |
| 4 | 84.3 | B | 81.8° | 79.7° | hip_sag |
| 5 | 89.2 | B | 87.6° | 78.0° | tempo_too_fast |
| 6 | 100.0 | A | 81.9° | 79.6° | — clean — |

| Metric | Measured |
|---|---|
| Designed faults caught | 7 / 7 (4 squat + 3 push-up), 0 false faults on the 7 clean reps |
| Mean ROM | squat 89.8°, push-up 69.5° |
| Mean tempo | squat 1.60 s/rep, push-up 1.23 s/rep |
| Analysis runtime (both sessions, 1,459 frames) | under 100 ms (exact value in `measured.json`) |
| Runtime dependencies | 0 |
| Tests | 41 passing (`python -m unittest discover -s tests`) |

On data where the ground truth is designed in, the analyser recovers exactly the intended reps and faults — the state machine and scoring separate clean form from each fault type without cross-talk.

## Setup

Requires Python 3.10+. The package itself has **zero runtime dependencies**; `Pillow` is only needed to regenerate the demo charts/CLI image.

### Linux / macOS

```bash
git clone https://github.com/AhmadFarazKha/poseform-ai.git
cd poseform-ai
python3 -m poseform analyze --input examples/squat_session.json --out-dir outputs
python3 -m poseform analyze --input examples/pushup_session.json --out-dir outputs
```

### Windows (PowerShell)

```powershell
git clone https://github.com/AhmadFarazKha/poseform-ai.git
cd poseform-ai
py -m poseform analyze --input examples\squat_session.json --out-dir outputs
py -m poseform analyze --input examples\pushup_session.json --out-dir outputs
```

### Demo images + measured numbers (optional)

```bash
pip install Pillow   # demo only, not a runtime dependency
python3 scripts/run_demo.py
```

Windows PowerShell: `py -m pip install Pillow` then `py scripts\run_demo.py`.

### Tests

```bash
python3 -m unittest discover -s tests -v
```

## Usage

```bash
# Analyse a session exported by your pose estimator
python3 -m poseform analyze --input my_squats.json --out-dir outputs

# Exercise missing from the JSON? Override it
python3 -m poseform analyze --input session.json --exercise pushup

# Regenerate the bundled synthetic examples
python3 -m poseform sample --out-dir examples
```

Input format (COCO-17 order: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles):

```json
{
  "exercise": "squat",
  "fps": 30,
  "source": "yolo11-pose",
  "frames": [
    {"t": 0.0, "keypoints": [[0.50, 0.20, 0.98], "... 17 total ..."]}
  ]
}
```

Library use:

```python
from poseform import load_session, analyse

report = analyse(load_session("my_squats.json"))
print(report.rep_count, report.partial_reps, report.mean_score, report.verdict)
for rep in report.reps:
    print(rep.index, rep.score, rep.grade, rep.faults)
```

## Project structure

```
poseform-ai/
├── poseform/          # package: keypoints, angles, analysis, report, sample, cli
├── tests/             # 41 stdlib unittest tests (geometry + ground-truth sessions)
├── examples/          # seeded synthetic squat/push-up keypoint sessions + notes
├── scripts/run_demo.py
├── outputs/           # reports JSON/MD, angle + score charts, CLI shot, measured.json
├── pyproject.toml
└── README.md
```

## Limitations (read this)

- **Keypoints in, feedback out.** PoseForm does not run a pose model, read video, or verify that keypoints came from a real person. Garbage keypoints in = garbage scores out; mean keypoint confidence is reported so weak input is visible.
- **2D angles are camera-view dependent.** A knee angle from a side view and a valgus ratio from a front view cannot both be perfect from one camera; the valgus signal is explicitly a *proxy* (knee vs ankle separation), not a clinical measurement.
- **Thresholds are coaching conventions, not medical truth.** Depth/lean/tempo limits are sensible defaults in `poseform/analysis.py`; tune them to the athlete and exercise variation. This is not medical advice or injury diagnosis.
- **Two exercises.** Squat and push-up ship today; the state machine generalises, but each new exercise needs its own primary signal and fault set (roadmap).
- **Single person, single set.** Multi-person tracking and set/rest segmentation belong upstream or in a future version.
- **Synthetic demo data.** The bundled sessions prove the analysis logic against known ground truth; they say nothing about any particular pose estimator's accuracy on real video.

## Roadmap

- More exercises: deadlift (hip hinge + back angle), lunge, plank hold, bicep curl
- Real-time streaming mode (frame-by-frame API for live feedback)
- YOLO-Pose / MediaPipe export adapters with example pipelines
- Per-athlete baseline calibration (personal depth/tempo targets)
- HTML report with skeleton replay from the stored angle series

## Credits and licenses

- Example keypoints are synthetic and seeded, generated by `poseform/sample.py` for this project; no real person or recording is used anywhere.
- COCO-17 keypoint layout follows the COCO person-keypoints convention used by YOLO-Pose and similar estimators; no model weights are bundled or required.
- Demo charts and CLI image rendered with [Pillow](https://python-pillow.org) (HPND license); not a runtime dependency.
- This project is released under the MIT License — see [LICENSE](LICENSE).

## Author

**Ahmad Faraz Khan** — Senior Full-Stack AI Engineer specialising in computer vision, pose estimation, health-tech AI, generative AI and LLM/RAG systems. Based in Islamabad, Pakistan, collaborating with teams in Rawalpindi and across Pakistan, and open to remote roles worldwide.

GitHub: https://github.com/AhmadFarazKha/poseform-ai
