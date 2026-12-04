"""Tests for src/feas_common.py and the pure logic of src/feas_label.py (no images, no window)."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import feas_common  # noqa: E402
import feas_label  # noqa: E402
from feas_common import FrameLabel  # noqa: E402


class LabelsCsvTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "tags" / "feasibility_v9.csv"

    def test_round_trip_and_frame_order(self):
        a = FrameLabel("v9_00011.jpg", (10, 20, 110, 220), True, True, (5, 6), True)
        b = FrameLabel("v9_00002.jpg", None, False, False, None, False)
        feas_common.write_labels("v9", {a.frame: a, b.frame: b}, self.path)
        lines = self.path.read_text().splitlines()
        self.assertEqual(lines[0], "frame,goalie_box,goalie_visible,number_readable,puck_xy,puck_visible")
        self.assertEqual(lines[1], "v9_00002.jpg,,0,0,,0")
        self.assertEqual(lines[2], "v9_00011.jpg,10 20 110 220,1,1,5 6,1")
        self.assertEqual(feas_common.read_labels("v9", self.path), {a.frame: a, b.frame: b})
        self.assertFalse(self.path.with_name(self.path.name + ".tmp").exists())

    def test_missing_file(self):
        self.assertEqual(feas_common.read_labels("v9", self.path), {})

    def test_empty_fields(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text("frame,goalie_box,goalie_visible,number_readable,puck_xy,puck_visible\n"
                             "v9_00001.jpg,,,,,\n")
        lab = feas_common.read_labels("v9", self.path)["v9_00001.jpg"]
        self.assertIsNone(lab.goalie_box)
        self.assertIsNone(lab.puck_xy)
        self.assertFalse(lab.goalie_visible or lab.number_readable or lab.puck_visible)

    def test_labels_path(self):
        self.assertEqual(feas_common.labels_path("v3").name, "feasibility_v3.csv")


class PickFramesTest(unittest.TestCase):
    def _pick(self, n: int) -> list[Path]:
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(1, n + 1):
                (Path(tmp) / f"v9_{i:05d}.jpg").touch()
            with mock.patch.object(feas_common, "frames_dir", return_value=Path(tmp)):
                return [Path(p.name) for p in feas_common.pick_frames("v9")]

    def test_300_frames(self):
        picked = self._pick(300)
        self.assertEqual(len(picked), 30)
        self.assertEqual(picked[0].name, "v9_00001.jpg")
        self.assertEqual(picked[-1].name, "v9_00300.jpg")
        self.assertEqual(picked, sorted(picked))
        self.assertEqual(picked, self._pick(300))

    def test_10_frames_deduplicated(self):
        picked = self._pick(10)
        self.assertEqual(len(picked), 10)
        self.assertEqual(len(set(picked)), 10)

    def test_no_frames(self):
        self.assertEqual(self._pick(0), [])


class IouTest(unittest.TestCase):
    def test_cases(self):
        self.assertEqual(feas_common.iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(feas_common.iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)
        self.assertAlmostEqual(feas_common.iou((0, 0, 10, 10), (5, 0, 15, 10)), 1 / 3)
        self.assertEqual(feas_common.iou((0, 0, 0, 0), (0, 0, 0, 0)), 0.0)


class KeyHandlingTest(unittest.TestCase):
    def setUp(self):
        self.lab = FrameLabel("f.jpg", (1, 2, 3, 4), True, True, (9, 9), True)

    def test_navigation_actions(self):
        for key, action in [("n", "next"), ("right", "next"), ("b", "back"),
                            ("left", "back"), ("q", "quit"), ("esc", "quit")]:
            self.assertEqual(feas_label.apply_key(self.lab, key, True)[2], action)

    def test_normalize_key(self):
        self.assertEqual(feas_label.normalize_key(ord("N")), "n")
        self.assertEqual(feas_label.normalize_key(27), "esc")
        self.assertEqual(feas_label.normalize_key(2424832), "left")
        self.assertEqual(feas_label.normalize_key(2555904), "right")
        self.assertEqual(feas_label.normalize_key(-1), "")

    def test_puck_mode_toggle_and_clear(self):
        _, mode, _ = feas_label.apply_key(self.lab, "p", False)
        self.assertTrue(mode)
        _, mode, _ = feas_label.apply_key(self.lab, "p", True)
        self.assertFalse(mode)
        lab, _, _ = feas_label.apply_key(self.lab, "x", False)
        self.assertIsNone(lab.puck_xy)
        self.assertFalse(lab.puck_visible)

    def test_number_toggle(self):
        lab, _, _ = feas_label.apply_key(self.lab, "r", False)
        self.assertFalse(lab.number_readable)
        lab, _, _ = feas_label.apply_key(lab, "r", False)
        self.assertTrue(lab.number_readable)

    def test_not_in_frame(self):
        lab, _, _ = feas_label.apply_key(self.lab, "s", False)
        self.assertFalse(lab.goalie_visible)
        self.assertIsNone(lab.goalie_box)
        self.assertFalse(lab.number_readable)
        lab, _, _ = feas_label.apply_key(lab, "s", False)
        self.assertTrue(lab.goalie_visible)

    def test_unknown_key_is_noop(self):
        self.assertEqual(feas_label.apply_key(self.lab, "z", True), (self.lab, True, None))

    def test_box_and_puck_setters(self):
        lab = feas_label.set_box(FrameLabel("f.jpg", goalie_visible=False), (1, 2, 3, 4))
        self.assertTrue(lab.goalie_visible)
        lab = feas_label.set_puck(lab, (7, 8))
        self.assertEqual((lab.puck_xy, lab.puck_visible), ((7, 8), True))


class CompleteTest(unittest.TestCase):
    def test_is_complete(self):
        self.assertTrue(feas_label.is_complete(FrameLabel("f", (1, 2, 3, 4), True)))
        self.assertTrue(feas_label.is_complete(FrameLabel("f", None, False)))
        self.assertFalse(feas_label.is_complete(FrameLabel("f", None, True)))

    def test_s_twice_gives_incomplete(self):
        lab = FrameLabel("f", (1, 2, 3, 4), True)
        lab, _, _ = feas_label.apply_key(lab, "s", False)
        self.assertTrue(feas_label.is_complete(lab))
        lab, _, _ = feas_label.apply_key(lab, "s", False)
        self.assertFalse(feas_label.is_complete(lab))


class CoordinatesTest(unittest.TestCase):
    def test_scale_fits_window(self):
        self.assertAlmostEqual(feas_label.view_scale(1920, 1080), 1600 / 1920)
        self.assertAlmostEqual(feas_label.view_scale(1280, 720), 1.25)

    def test_drag_to_original_pixels(self):
        box = feas_label.drag_to_box((100, 50), (20, 10), 0.5, 1920, 1080)
        self.assertEqual(box, (40, 20, 200, 100))

    def test_drag_clamped_and_tiny_rejected(self):
        self.assertEqual(feas_label.drag_to_box((-5, -5), (5000, 5000), 0.5, 100, 80), (0, 0, 99, 79))
        self.assertIsNone(feas_label.drag_to_box((10, 10), (12, 40), 1.0, 100, 100))

    def test_first_unlabeled(self):
        labs = {"a": FrameLabel("a"), "b": FrameLabel("b")}
        self.assertEqual(feas_label.first_unlabeled(["a", "b", "c"], labs), 2)
        self.assertIsNone(feas_label.first_unlabeled(["a", "b"], labs))


if __name__ == "__main__":
    unittest.main()
