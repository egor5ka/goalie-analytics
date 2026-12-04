"""Tests for the pure functions in src/feas_report.py (synthetic numbers and tiny arrays)."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import feas_report as fr  # noqa: E402
from feas_common import FrameLabel  # noqa: E402


def metrics(fmt="broadcast", labels=None, auto=None, scorebar=None, vid="v1"):
    return fr.collect_metrics(vid, fmt, labels or {}, auto, scorebar)


AUTO = {
    "yolo": {"recall_iou_0.5": {"k": 9, "n": 10}, "recall_iou_0.3": {"k": 10, "n": 10}},
    "camera_motion": {"camera": "moving", "still_pairs_pct": 5.0, "short_gap": {"median_pct": 2.34}},
    "sharpness": {"frame_median": 120.4, "goalie_crop_median": 55.2},
}
LABELS = {
    "a.jpg": FrameLabel("a.jpg", (0, 0, 10, 100), True, True),
    "b.jpg": FrameLabel("b.jpg", (0, 0, 10, 60), True, False),
    "c.jpg": FrameLabel("c.jpg", None, False),
    "d.jpg": FrameLabel("d.jpg", (0, 0, 10, 80), True, False),
}


class PctTest(unittest.TestCase):
    def test_zero_denominator(self):
        self.assertIsNone(fr.pct(0, 0))
        self.assertEqual(fr.pct(1, 4), 25.0)

    def test_fmt(self):
        self.assertEqual(fr.fmt_pct(None, "x"), "x")
        self.assertEqual(fr.fmt_pct(33.3, "x"), "33%")

    def test_label_stats(self):
        s = fr.label_stats(LABELS)
        self.assertEqual((s["n_labeled"], s["n_visible"]), (4, 3))
        self.assertEqual(s["visible_pct"], 75.0)
        self.assertEqual(s["height_median"], 80.0)
        self.assertAlmostEqual(s["number_pct"], 100 / 3)
        empty = fr.label_stats({})
        self.assertIsNone(empty["visible_pct"])
        self.assertIsNone(empty["number_pct"])


class RowTest(unittest.TestCase):
    def test_missing_inputs(self):
        row = fr.format_row(metrics("broadcast"))
        self.assertEqual(len(row), len(fr.COLUMNS))
        self.assertEqual(row[2], "not labeled")
        self.assertEqual(row[4], "not run")
        self.assertEqual(row[6:8], ["not labeled", "not labeled"])
        self.assertEqual(row[10:], ["not run"] * 3)

    def test_not_applicable(self):
        row = fr.format_row(metrics("fixed", vid="v3"))
        self.assertEqual(row[10:], ["–"] * 3)

    def test_full_row(self):
        sb = {"read_pct": 95, "clock_consistent_pct": 91,
              "goal_match": {"matched": 2, "known_in_window": 3, "misses": 1, "false_positives": 0}}
        row = fr.format_row(metrics("broadcast", LABELS, AUTO, sb))
        self.assertEqual(row[:2], ["v1", "broadcast"])
        self.assertTrue(row[2].startswith("3/4 (75%, 95% CI "))
        self.assertEqual(row[3], "80")
        self.assertIn("9/10 (90%, 95% CI", row[4])
        self.assertTrue(row[4].endswith("/ 10/10 (100%)"))
        self.assertEqual(row[8], "moving (still 5%, 1-frame 2.3%)")
        self.assertEqual(row[9], "120 (55)")
        self.assertEqual(row[10:], ["95%", "91%", "2/3 (misses 1, FP 0)"])

    def test_scorebar_on_fixed_format(self):
        row = fr.format_row(metrics("fixed", None, None, {"read_pct": 80, "clock_consistent_pct": None},
                                    vid="v4"))
        self.assertEqual(row[10:], ["80%", "–", "–"])

    def test_nan_clock_is_dash(self):
        row = fr.format_row(metrics("broadcast", None, None, {"read_pct": 80, "clock_consistent_pct": float("nan")}))
        self.assertEqual(row[11], "–")

    def test_auto_without_labels(self):
        auto = {**AUTO, "yolo": {"recall_iou_0.5": None}}
        row = fr.format_row(metrics("fixed", None, auto, vid="v3"))
        self.assertEqual((row[4], row[6]), ("not labeled", "not labeled"))


class WilsonTest(unittest.TestCase):
    def test_24_of_30(self):
        lo, hi = fr.wilson(24, 30)
        self.assertAlmostEqual(lo, 0.63, places=2)
        self.assertAlmostEqual(hi, 0.90, places=2)

    def test_zero_n(self):
        self.assertEqual(fr.wilson(0, 0), (0.0, 1.0))
        self.assertEqual(fr.fmt_kn(0, 0), "not labeled")

    def test_cell(self):
        self.assertEqual(fr.fmt_kn(24, 30), "24/30 (80%, 95% CI 63–90%)")

    def test_borderline(self):
        self.assertTrue(fr.borderline(22, 30, 80.0))   # 24 +/- 2
        self.assertFalse(fr.borderline(21, 30, 80.0))
        self.assertFalse(fr.borderline(5, 0, 80.0))


class MeaningTest(unittest.TestCase):
    def m(self, **kw):
        base = {"id": "v1", "height_median": 200.0, "yolo05": {"k": 27, "n": 30}, "n_readable": 15,
                "n_visible": 30, "camera": "fixed", "still_pct": 95.0, "clock_pct": None}
        return [{**base, **kw}]

    def test_hard_rules(self):
        text = " ".join(fr.what_this_means(
            "broadcast", self.m(height_median=50.0, yolo05={"k": 3, "n": 30}, n_readable=3, camera="moving",
                                clock_pct=50.0)))
        self.assertIn("jersey OCR and pose look hard", text)
        self.assertIn("another cue", text)
        self.assertIn("Looks hard: YOLO", text)
        self.assertEqual(len(fr.what_this_means("broadcast", self.m(
            height_median=50.0, yolo05={"k": 3, "n": 30}, n_readable=3, camera="moving", clock_pct=50.0))), 5)

    def test_easy_rules(self):
        text = " ".join(fr.what_this_means("broadcast", self.m(clock_pct=95.0)))
        self.assertIn("pretrained detection is enough", text)
        self.assertIn("reliable event clock", text)
        self.assertIn("fixed camera", text)

    def test_moving_needs_registration(self):
        text = " ".join(fr.what_this_means("broadcast", self.m(camera="moving")))
        self.assertIn("rink registration", text)

    def test_clock_rule_follows_data_not_format(self):
        self.assertIn("clock", " ".join(fr.what_this_means("fixed", self.m(clock_pct=95.0))))
        self.assertNotIn("clock", " ".join(fr.what_this_means("fixed", self.m())))

    def test_borderline_and_mixed(self):
        text = " ".join(fr.what_this_means("fixed", self.m(yolo05={"k": 23, "n": 30}, camera="mixed/cuts",
                                                          still_pct=50.0)))
        self.assertIn("(borderline)", text)
        self.assertIn("cut detection", text)

    def test_empty(self):
        self.assertEqual(fr.what_this_means("fixed", []), ["No videos of this format."])
        self.assertIn("Not enough data", fr.what_this_means("fixed", [metrics("fixed")])[0])


class MarkdownTest(unittest.TestCase):
    def test_deterministic_and_sections(self):
        ms = [metrics("broadcast"), metrics("fixed", vid="v3")]
        a, b = fr.build_markdown(ms), fr.build_markdown(ms)
        self.assertEqual(a, b)
        for h in ("## Definitions", "## What this means", "### broadcast", "### fixed", "### tracking", "### behind_net"):
            self.assertIn(h, a)


class GridTest(unittest.TestCase):
    def test_seven_crops_two_rows(self):
        crops = [(np.full((50, 30, 3), 128, np.uint8), f"{i:05d}") for i in range(7)]
        grid = fr.make_grid(crops)
        self.assertEqual(grid.shape, (2 * (fr.CROP_H + fr.CAPTION_H), 6 * fr.CELL_W, 3))
        self.assertEqual(fr.grid_size(7), grid.shape[:2])
        self.assertEqual(fr.grid_size(6)[0], fr.CROP_H + fr.CAPTION_H)

    def test_pad_box_clips(self):
        self.assertEqual(fr.pad_box((10, 10, 110, 110), 115, 200), (0, 0, 115, 120))

    def test_caption(self):
        self.assertEqual(fr.crop_caption("v3_00012.jpg", FrameLabel("x", number_readable=True)), "00012 #")
        self.assertEqual(fr.crop_caption("v3_00012.jpg", FrameLabel("x")), "00012")


if __name__ == "__main__":
    unittest.main()
