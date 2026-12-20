# Bundled example data (synthetic)

`squat_session.json` and `pushup_session.json` are **synthetic, seeded
COCO-17 keypoint sequences generated for this project** by
`poseform/sample.py` — a parametric 2D skeleton, no real person, no
camera, no pose model. Regenerate byte-identical copies any time with:

```bash
python3 -m poseform sample --out-dir examples
```

Design (ground truth the analyser must recover):

- **Squat, 8 attempts:** 4 clean reps, 1 shallow (partial), 1 knee-valgus,
  1 excessive trunk lean, 1 too-fast tempo.
- **Push-up, 6 attempts:** 3 clean reps, 1 shallow (partial), 1 hip sag,
  1 too-fast tempo.

Real use replaces these files with keypoints exported upstream by
YOLO-Pose / MediaPipe Pose in the same JSON shape (see the main README);
the analysis code is identical either way.
