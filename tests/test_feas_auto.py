"""Tests for the pure functions in src/feas_auto.py (no images, no models)."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import feas_auto  # noqa: E402
from feas_common import FrameLabel  # noqa: E402


class MotionTest(unittest.TestCase):
    def test_pure_translation(self):
        m = [[1, 0, 3], [0, 1, 4]]
        self.assertAlmostEqual(feas_auto.center_motion_pct(m, 640, 360), 5 / 640 * 100)

    def test_pure_zoom_about_center_is_zero(self):
        s, w, h = 1.2, 640, 360
        m = [[s, 0, (1 - s) * w / 2], [0, s, (1 - s) * h / 2]]
        self.assertAlmostEqual(feas_auto.center_motion_pct(m, w, h), 0.0, places=9)

    def test_zoom_about_origin_is_not_translation(self):
        # matrix translation is 0 but the center moves by 10% of w/2 horizontally
        m = [[1.1, 0, 0], [0, 1.1, 0]]
        self.assertGreater(feas_auto.center_motion_pct(m, 640, 360), 5.0)

    def test_pair_validity(self):
        self.assertTrue(feas_auto.pair_is_valid(30, 100))
        self.assertFalse(feas_auto.pair_is_valid(29, 40))
        self.assertFalse(feas_auto.pair_is_valid(30, 101))  # ratio 0.297
        self.assertFalse(feas_auto.pair_is_valid(0, 0))

    def test_still_pairs_counts_invalid_against(self):
        self.assertEqual(feas_auto.still_pairs_pct([0.1, 0.2, 3.0], 4), 50.0)
        self.assertIsNone(feas_auto.still_pairs_pct([], 0))
        self.assertEqual(feas_auto.still_pairs_pct([0.5], 1), 0.0)  # 0.5 is not still

    def test_classify_boundaries(self):
        c = feas_auto.classify_camera
        self.assertEqual(c(80.0), "fixed")
        self.assertEqual(c(79.9), "mixed/cuts")
        self.assertEqual(c(20.1), "mixed/cuts")
        self.assertEqual(c(20.0), "moving")
        self.assertEqual(c(None), "unknown")


class PuckTest(unittest.TestCase):
    BOX = (100, 100, 140, 200)  # height 100, center (120, 150)

    def test_inside_and_boundary(self):
        self.assertTrue(feas_auto.puck_near_net(self.BOX, (120, 350), True))   # exactly 2h
        self.assertFalse(feas_auto.puck_near_net(self.BOX, (120, 351), True))

    def test_not_visible_or_missing(self):
        self.assertFalse(feas_auto.puck_near_net(self.BOX, (120, 150), False))
        self.assertFalse(feas_auto.puck_near_net(self.BOX, None, True))
        self.assertFalse(feas_auto.puck_near_net(None, (1, 1), True))
        self.assertFalse(feas_auto.puck_near_net((0, 5, 10, 5), (1, 1), True))

    def test_counts(self):
        labs = [
            FrameLabel("a", self.BOX, True, False, (120, 150), True),
            FrameLabel("b", self.BOX, True, False, None, False),
            FrameLabel("c", None, True, False, (5, 5), True),  # puck visible, no box
            FrameLabel("d", self.BOX, False),
        ]
        c = feas_auto.puck_counts(labs)
        self.assertEqual((c["puck_visible"]["k"], c["puck_visible"]["n"]), (2, 4))
        self.assertEqual((c["near_goalie"]["k"], c["near_goalie"]["n"]), (1, 2))
        empty = feas_auto.puck_counts([])
        self.assertIsNone(empty["puck_visible"]["pct"])
        self.assertEqual(empty["near_goalie"]["n"], 0)


class YoloStatsTest(unittest.TestCase):
    def test_recall_and_unmatched(self):
        labels = {
            "a.jpg": FrameLabel("a.jpg", (0, 0, 10, 10), True),
            "b.jpg": FrameLabel("b.jpg", (0, 0, 10, 10), True),
            "c.jpg": FrameLabel("c.jpg", (0, 0, 10, 10), True),   # not processed (missing file)
            "d.jpg": FrameLabel("d.jpg", None, False),
        }
        persons = {"a.jpg": [(0, 0, 10, 10)], "b.jpg": [(0, 0, 10, 5)], "d.jpg": []}
        st = feas_auto.yolo_stats(labels, persons)
        self.assertEqual(st["recall_iou_0.5"]["k"], 2)   # a: 1.0, b: 0.5
        self.assertEqual(st["recall_iou_0.5"]["n"], 2)
        self.assertEqual(st["recall_iou_0.3"]["k"], 2)
        self.assertEqual(st["median_best_iou"], 0.75)

    def test_split_labeled_unmatched(self):
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a.jpg").write_bytes(b"x")
            labels = {"a.jpg": FrameLabel("a.jpg"), "zz.jpg": FrameLabel("zz.jpg")}
            with mock.patch.object(feas_auto, "frames_dir", return_value=Path(tmp)):
                present, missing = feas_auto.split_labeled("v9", labels)
        self.assertEqual([p.name for p in present], ["a.jpg"])
        self.assertEqual(missing, ["zz.jpg"])


class SummaryTest(unittest.TestCase):
    def test_summarize(self):
        s = feas_auto.summarize([1, 2, 3, 4, 5])
        self.assertEqual((s["median"], s["n"]), (3.0, 5))
        self.assertAlmostEqual(s["p10"], 1.4)
        self.assertAlmostEqual(s["p90"], 4.6)

    def test_summarize_empty(self):
        self.assertIsNone(feas_auto.summarize([])["median"])

    def test_best_iou(self):
        self.assertEqual(feas_auto.best_iou((0, 0, 10, 10), []), 0.0)
        self.assertAlmostEqual(feas_auto.best_iou((0, 0, 10, 10), [(0, 0, 10, 10), (50, 50, 60, 60)]), 1.0)

    def test_motion_mask(self):
        mask = feas_auto.motion_mask((100, 200), (400, 200), [40, 40, 100, 20])
        self.assertEqual(mask[0, 0], 0)
        self.assertEqual(mask[99, 0], 0)
        self.assertEqual(mask[50, 150], 255)
        self.assertEqual(mask[25, 30], 0)  # region scaled by 0.5: x 20..70, y 20..30


if __name__ == "__main__":
    unittest.main()
