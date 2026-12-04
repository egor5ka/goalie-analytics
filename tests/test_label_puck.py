"""Tests for src/label_puck.py logic, puck-only labels in feas_common, and incremental puck_detect (synthetic)."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import feas_common  # noqa: E402
import label_puck  # noqa: E402
from build_puck_dataset import frame_label_lines  # noqa: E402
from feas_common import FrameLabel  # noqa: E402
from puck_detect import new_label_names  # noqa: E402

NAMES = [f"v9_{i:05d}.jpg" for i in range(1, 301)]
GOALIE_DET = [(3, 800.0, 100.0, 900.0, 300.0, 0.9)]


class QueueTest(unittest.TestCase):
    def setUp(self):
        self.exclude = set(NAMES[::10])  # 30 frames
        self.q = label_puck.build_queue(NAMES, self.exclude, 60)

    def test_size_exclusion_unique(self):
        self.assertEqual(len(self.q), 60)
        self.assertEqual(len(set(self.q)), 60)
        self.assertFalse(set(self.q) & self.exclude)

    def test_deterministic_and_input_order_independent(self):
        self.assertEqual(self.q, label_puck.build_queue(list(reversed(NAMES)), self.exclude, 60))

    def test_first_half_spread_over_video(self):
        idx = sorted(NAMES.index(n) for n in self.q[:30])
        self.assertLess(idx[0], 20)
        self.assertGreater(idx[-1], 280)
        gaps = np.diff(idx)
        self.assertLess(gaps.max(), 2.5 * gaps.min() + 1)

    def test_small_pool_returns_all(self):
        self.assertEqual(label_puck.build_queue(NAMES[:5], set(), 60), NAMES[:5])

    def test_first_unlabeled_and_status(self):
        labels = {self.q[0]: label_puck.mark(self.q[0], "none")}
        self.assertEqual(label_puck.first_unlabeled(self.q, labels), 1)
        self.assertEqual(label_puck.status(None), "unlabeled")
        self.assertEqual(label_puck.status(labels[self.q[0]]), "none")
        self.assertEqual(label_puck.status(label_puck.mark("a", "unsure")), "unsure")
        self.assertEqual(label_puck.status(label_puck.mark("a", "visible", (1, 2))), "visible")

    def test_inset_avoids_cursor(self):
        x, y = label_puck.inset_origin((100, 100), 1600, 900, 200)
        self.assertGreater(x, 800)
        self.assertGreater(y, 450)
        x, y = label_puck.inset_origin((1500, 800), 1600, 900, 200)
        self.assertLess(x, 800)
        self.assertLess(y, 450)

    def test_crop_padded_edges(self):
        img = np.full((100, 100, 3), 7, np.uint8)
        c = label_puck.crop_padded(img, 0, 0, 10)
        self.assertEqual(c.shape, (10, 10, 3))
        self.assertEqual(int(c[0, 0, 0]), 0)
        self.assertEqual(int(c[9, 9, 0]), 7)


class PuckFilesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.pp, self.fp = self.dir / "puck_v9.csv", self.dir / "feasibility_v9.csv"

    def test_round_trip_and_columns(self):
        labs = {"b.jpg": label_puck.mark("b.jpg", "visible", (10, 20)), "a.jpg": label_puck.mark("a.jpg", "none"),
                "c.jpg": label_puck.mark("c.jpg", "unsure")}
        feas_common.write_puck_file("v9", labs, self.pp)
        self.assertEqual(self.pp.read_text().splitlines()[0], "frame,puck_xy,puck_visible,unsure")
        self.assertEqual(feas_common.read_puck_file("v9", self.pp), labs)
        self.assertEqual(feas_common.read_puck_file("v9", self.dir / "none.csv"), {})

    def test_merge(self):
        feas_common.write_puck_file("v9", {
            "a.jpg": label_puck.mark("a.jpg", "visible", (1, 1)),   # also in feasibility: feasibility wins
            "b.jpg": label_puck.mark("b.jpg", "visible", (2, 2)),
            "c.jpg": label_puck.mark("c.jpg", "unsure"),            # dropped
            "d.jpg": label_puck.mark("d.jpg", "none"),
        }, self.pp)
        feas_common.write_labels("v9", {"a.jpg": FrameLabel("a.jpg", goalie_box=(1, 2, 3, 4), puck_xy=(9, 9),
                                                           puck_visible=True)}, self.fp)
        m = feas_common.read_puck_labels("v9", self.fp, self.pp)
        self.assertEqual(sorted(m), ["a.jpg", "b.jpg", "d.jpg"])
        self.assertEqual(m["a.jpg"].puck_xy, (9, 9))
        self.assertTrue(m["a.jpg"].goalie_labeled)
        self.assertFalse(m["b.jpg"].goalie_labeled)
        self.assertEqual(m["b.jpg"].puck_xy, (2, 2))
        self.assertFalse(m["d.jpg"].puck_visible)


class GoalieRuleTest(unittest.TestCase):
    def test_puck_only_frame_pseudo_labels_goalie(self):
        lab = label_puck.mark("x.jpg", "visible", (50, 60))
        classes = [l.split()[0] for l in frame_label_lines(lab, GOALIE_DET, 1920, 1080)]
        self.assertEqual(classes, ["3", "5"])  # pseudo goalie, then our puck

    def test_labeled_goalie_not_visible_keeps_no_own_box(self):
        lab = FrameLabel("y.jpg", goalie_visible=False, puck_visible=False)
        self.assertEqual(frame_label_lines(lab, [], 1920, 1080), [])

    def test_own_box_suppresses_overlapping_pseudo(self):
        lab = FrameLabel("z.jpg", goalie_box=(800, 100, 900, 300))
        self.assertEqual(len(frame_label_lines(lab, GOALIE_DET, 1920, 1080)), 1)


class NewWindowsTest(unittest.TestCase):
    def test_only_unseen_labels(self):
        windows = [{"label_frame": "a.jpg"}, {"label_frame": None}]
        self.assertEqual(new_label_names(["a.jpg", "b.jpg", "c.jpg"], windows), ["b.jpg", "c.jpg"])
        self.assertEqual(new_label_names(["a.jpg"], windows), [])
        self.assertEqual(new_label_names(["a.jpg"], []), ["a.jpg"])


if __name__ == "__main__":
    unittest.main()
