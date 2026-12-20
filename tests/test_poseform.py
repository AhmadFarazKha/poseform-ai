"""PoseForm AI tests: known-value geometry, state machine, faults, CLI."""
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poseform import analyse, frame_angles, joint_angle, load_session  # noqa: E402
from poseform.angles import (  # noqa: E402
    distance, midpoint, moving_average, segment_angle_from_vertical)
from poseform.keypoints import Frame, parse_session  # noqa: E402
from poseform.report import render_json, render_markdown  # noqa: E402
from poseform.sample import generate_samples  # noqa: E402


def flat_frame(kp_overrides=None):
    """17 keypoints on a grid, with named overrides, as a Frame."""
    from poseform.keypoints import INDEX
    kps = [(0.1 + 0.04 * i, 0.5, 0.9) for i in range(17)]
    for name, xy in (kp_overrides or {}).items():
        kps[INDEX[name]] = (xy[0], xy[1], 0.9)
    return Frame(t=0.0, keypoints=kps)


class TestGeometry(unittest.TestCase):
    def test_straight_line_is_180(self):
        self.assertAlmostEqual(joint_angle((0, 0), (1, 0), (2, 0)), 180.0)

    def test_right_angle_is_90(self):
        self.assertAlmostEqual(joint_angle((0, 1), (0, 0), (1, 0)), 90.0)

    def test_45_degrees(self):
        self.assertAlmostEqual(
            joint_angle((1, 1), (0, 0), (1, 0)), 45.0, places=6)

    def test_60_degrees_equilateral(self):
        a, b, c = (0, 0), (1, 0), (0.5, math.sqrt(3) / 2)
        self.assertAlmostEqual(joint_angle(a, b, c), 60.0, places=6)

    def test_degenerate_segment_is_180_not_crash(self):
        self.assertEqual(joint_angle((1, 1), (1, 1), (2, 2)), 180.0)

    def test_angle_scale_invariant_pixels_vs_normalised(self):
        a = joint_angle((0.45, 0.52), (0.46, 0.70), (0.46, 0.92))
        b = joint_angle((450, 520), (460, 700), (460, 920))
        self.assertAlmostEqual(a, b, places=6)

    def test_midpoint_and_distance(self):
        self.assertEqual(midpoint((0, 0), (2, 4)), (1.0, 2.0))
        self.assertAlmostEqual(distance((0, 0), (3, 4)), 5.0)

    def test_trunk_vertical_is_zero_lean(self):
        # shoulder directly above hip in image coords (smaller y)
        self.assertAlmostEqual(
            segment_angle_from_vertical((0.5, 0.3), (0.5, 0.6)), 0.0)

    def test_trunk_45_degree_lean(self):
        self.assertAlmostEqual(
            segment_angle_from_vertical((0.8, 0.3), (0.5, 0.6)), 45.0,
            places=6)

    def test_moving_average_smooths_spike(self):
        out = moving_average([0.0, 0.0, 10.0, 0.0, 0.0], window=5)
        self.assertLess(out[2], 10.0)
        self.assertAlmostEqual(out[2], 2.0, places=6)

    def test_moving_average_window_one_is_identity(self):
        self.assertEqual(moving_average([1.0, 2.0], window=1), [1.0, 2.0])

    def test_frame_angles_keys_and_valgus_ratio(self):
        frame = flat_frame({
            "left_ankle": (0.40, 0.92), "right_ankle": (0.60, 0.92),
            "left_knee": (0.47, 0.70), "right_knee": (0.53, 0.70)})
        angles = frame_angles(frame)
        self.assertIn("left_knee", angles)
        self.assertIn("trunk_lean", angles)
        # knee separation 0.06 / ankle separation 0.20 = 0.30
        self.assertAlmostEqual(angles["knee_valgus_ratio"], 0.30, places=6)


class TestParsing(unittest.TestCase):
    def _session_dict(self, n=10):
        return {"exercise": "squat", "fps": 30, "frames": [
            {"t": i / 30, "keypoints": [[0.5, 0.5, 0.9]] * 17}
            for i in range(n)]}

    def test_parse_valid(self):
        s = parse_session(self._session_dict())
        self.assertEqual(s.exercise, "squat")
        self.assertEqual(len(s.frames), 10)

    def test_bare_list_with_override(self):
        s = parse_session(self._session_dict()["frames"],
                          exercise_override="pushup")
        self.assertEqual(s.exercise, "pushup")

    def test_push_up_alias_normalised(self):
        data = self._session_dict()
        data["exercise"] = "push-up"
        self.assertEqual(parse_session(data).exercise, "pushup")

    def test_wrong_keypoint_count_rejected(self):
        data = self._session_dict()
        data["frames"][0]["keypoints"] = [[0.5, 0.5]] * 16
        with self.assertRaises(ValueError):
            parse_session(data)

    def test_too_few_frames_rejected(self):
        with self.assertRaises(ValueError):
            parse_session(self._session_dict(n=3))

    def test_unknown_exercise_rejected(self):
        data = self._session_dict()
        data["exercise"] = "deadlift"
        with self.assertRaises(ValueError):
            parse_session(data)

    def test_non_finite_rejected(self):
        data = self._session_dict()
        data["frames"][0]["keypoints"][0] = [float("nan"), 0.5, 0.9]
        with self.assertRaises(ValueError):
            parse_session(data)

    def test_dict_keypoints_accepted(self):
        data = self._session_dict()
        data["frames"][0]["keypoints"] = [
            {"x": 0.5, "y": 0.5, "confidence": 0.8}] * 17
        self.assertEqual(parse_session(data).frames[0].confidence("nose"), 0.8)

    def test_confidence_clamped(self):
        data = self._session_dict()
        data["frames"][0]["keypoints"][0] = [0.5, 0.5, 1.7]
        self.assertEqual(parse_session(data).frames[0].confidence("nose"), 1.0)

    def test_decreasing_timestamps_rejected(self):
        data = self._session_dict()
        data["frames"][5]["t"] = 0.0
        with self.assertRaises(ValueError):
            parse_session(data)


class TestSyntheticSessions(unittest.TestCase):
    """Ground truth: designed reps/faults in poseform/sample.py."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        squat_path, pushup_path = generate_samples(cls.tmp.name)
        cls.squat = analyse(load_session(squat_path))
        cls.pushup = analyse(load_session(pushup_path))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_squat_rep_count(self):
        self.assertEqual(self.squat.rep_count, 7)
        self.assertEqual(self.squat.partial_reps, 1)
        self.assertEqual(len(self.squat.reps), 8)

    def test_pushup_rep_count(self):
        self.assertEqual(self.pushup.rep_count, 5)
        self.assertEqual(self.pushup.partial_reps, 1)

    def test_squat_designed_faults_exactly(self):
        self.assertEqual(self.squat.fault_counts, {
            "insufficient_depth": 1, "knee_valgus": 1,
            "excessive_trunk_lean": 1, "tempo_too_fast": 1})

    def test_pushup_designed_faults_exactly(self):
        self.assertEqual(self.pushup.fault_counts, {
            "insufficient_depth": 1, "hip_sag": 1, "tempo_too_fast": 1})

    def test_clean_reps_score_100(self):
        for report in (self.squat, self.pushup):
            clean = [r for r in report.reps if not r.faults]
            self.assertGreaterEqual(len(clean), 3)
            self.assertTrue(all(r.score == 100.0 for r in clean))

    def test_faulty_reps_score_below_clean(self):
        for report in (self.squat, self.pushup):
            for rep in report.reps:
                if rep.faults:
                    self.assertLess(rep.score, 100.0)

    def test_shallow_rep_is_partial_with_shallow_angle(self):
        shallow = self.squat.reps[2]
        self.assertTrue(shallow.partial)
        self.assertGreater(shallow.min_angle, 105.0)

    def test_deep_squat_angle_and_rom(self):
        self.assertLess(self.squat.reps[0].min_angle, 80.0)
        self.assertGreater(self.squat.mean_rom_deg, 80.0)

    def test_valgus_ratio_drops_on_valgus_rep(self):
        self.assertLess(self.squat.reps[3].metrics["min_valgus_ratio"], 0.8)
        self.assertGreaterEqual(
            self.squat.reps[0].metrics["min_valgus_ratio"], 0.8)

    def test_trunk_lean_peaks_on_lean_rep(self):
        leans = [r.metrics["max_trunk_lean"] for r in self.squat.reps]
        self.assertEqual(max(leans), leans[5])
        self.assertGreater(leans[5], 45.0)

    def test_hip_sag_body_line(self):
        self.assertLess(self.pushup.reps[3].metrics["min_body_line"], 160.0)
        self.assertGreaterEqual(
            self.pushup.reps[0].metrics["min_body_line"], 160.0)

    def test_fast_rep_tempo(self):
        self.assertLess(self.squat.reps[6].duration_s, 1.2)
        self.assertGreater(self.squat.reps[0].duration_s, 1.2)

    def test_eccentric_plus_concentric_equals_duration(self):
        for rep in self.squat.reps:
            self.assertAlmostEqual(
                rep.eccentric_s + rep.concentric_s, rep.duration_s, places=1)

    def test_grades_and_verdict(self):
        self.assertEqual(self.squat.reps[0].grade, "A")
        self.assertIn(self.squat.verdict,
                      ("EXCELLENT", "GOOD", "FAIR", "NEEDS WORK"))
        self.assertGreater(self.squat.mean_score, 80.0)

    def test_synthetic_label_carried_through(self):
        self.assertTrue(self.squat.synthetic)
        self.assertIn("synthetic", render_markdown(self.squat).lower())

    def test_json_report_round_trip(self):
        data = json.loads(render_json(self.squat))
        self.assertEqual(data["rep_count"], 7)
        self.assertEqual(len(data["series_angle"]), data["frames"])
        self.assertIn("advice", data["reps"][2])

    def test_sample_generation_deterministic(self):
        with tempfile.TemporaryDirectory() as other:
            again, _ = generate_samples(other)
            original = Path(self.tmp.name) / "squat_session.json"
            self.assertEqual(original.read_bytes(), again.read_bytes())


class TestEdgeCases(unittest.TestCase):
    def test_no_reps_when_standing_still(self):
        data = {"exercise": "squat", "fps": 30, "frames": [
            {"t": i / 30, "keypoints": [[0.5, 0.5, 0.9]] * 17}
            for i in range(60)]}
        report = analyse(parse_session(data))
        self.assertEqual(len(report.reps), 0)
        self.assertEqual(report.verdict, "NO REPS DETECTED")

    def test_cli_analyze_and_bad_input_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            squat_path, _ = generate_samples(tmp)
            ok = subprocess.run(
                [sys.executable, "-m", "poseform", "analyze",
                 "--input", str(squat_path), "--out-dir", tmp],
                cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertTrue((Path(tmp) / "squat_report.json").exists())
            bad = subprocess.run(
                [sys.executable, "-m", "poseform", "analyze",
                 "--input", str(Path(tmp) / "missing.json"),
                 "--out-dir", tmp],
                cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)


if __name__ == "__main__":
    unittest.main()
