import tempfile
import unittest
from pathlib import Path

from build_puck_dataset import (FOLDS, GOALIE, fold_train_list, frame_label_lines, pseudo_lines, puck_line,
                                repeat_list, split_hockeyai, count_labels)
from feas_common import FrameLabel
from puck_detect import dets_path, OUT_DIR

W, H = 1920, 1080


class PuckLineTests(unittest.TestCase):
    def test_default_size(self):
        parts = puck_line((960, 540), [], W, H).split()
        self.assertEqual(parts[0], "5")
        self.assertAlmostEqual(float(parts[1]), 0.5)
        self.assertAlmostEqual(float(parts[2]), 0.5)
        self.assertAlmostEqual(float(parts[3]), 0.0092, places=5)
        self.assertAlmostEqual(float(parts[4]), 0.013, places=5)

    def test_matching_detection_gives_size_not_centre(self):
        dets = [(5, 950.0, 530.0, 970.0, 552.0, 0.06)]  # centre (960, 541), 20x22
        parts = puck_line((962, 540), dets, W, H).split()
        self.assertAlmostEqual(float(parts[1]), 962 / W, places=5)
        self.assertAlmostEqual(float(parts[3]), 20 / W, places=5)
        self.assertAlmostEqual(float(parts[4]), 22 / H, places=5)

    def test_far_or_weak_detection_ignored(self):
        far = [(5, 100.0, 100.0, 120.0, 120.0, 0.9)]
        weak = [(5, 950.0, 530.0, 970.0, 552.0, 0.01)]
        for dets in (far, weak):
            self.assertAlmostEqual(float(puck_line((960, 540), dets, W, H).split()[3]), 0.0092, places=5)


class PseudoTests(unittest.TestCase):
    def test_goalie_overlap_filter_and_no_model_pucks(self):
        dets = [(3, 100.0, 100.0, 200.0, 300.0, 0.9),   # overlaps our box -> dropped
                (3, 800.0, 100.0, 900.0, 300.0, 0.9),   # other goalie -> kept
                (4, 400.0, 400.0, 450.0, 500.0, 0.8),
                (4, 400.0, 400.0, 450.0, 500.0, 0.3),   # low conf
                (5, 600.0, 600.0, 610.0, 612.0, 0.9)]   # puck never kept
        lines = pseudo_lines(dets, (105, 100, 205, 300), W, H)
        self.assertEqual([l.split()[0] for l in lines], ["3", "4"])

    def test_frame_lines(self):
        lab = FrameLabel("x.jpg", goalie_box=(100, 100, 200, 300), goalie_visible=True, puck_xy=(50, 60), puck_visible=True)
        classes = [l.split()[0] for l in frame_label_lines(lab, [(3, 100.0, 100.0, 200.0, 300.0, 0.9)], W, H)]
        self.assertEqual(classes, ["3", "5"])
        bg = FrameLabel("y.jpg", goalie_visible=False, puck_visible=False)
        self.assertEqual(frame_label_lines(bg, [], W, H), [])


class FoldTests(unittest.TestCase):
    def setUp(self):
        self.youth = {v: [f"/d/youth/{v}/images/{v}_{i}.jpg" for i in range(3)] for v in ["v1", "v2", "v3", "v4", "v5"]}

    def test_no_test_game_frames(self):
        for fold, (train_ids, test_ids) in FOLDS.items():
            self.assertFalse(set(train_ids) & set(test_ids))
            lst = fold_train_list(["/d/hockeyai/images/a.jpg"], self.youth, train_ids, 4)
            for t in test_ids:
                self.assertFalse([p for p in lst if f"/youth/{t}/" in p])
            self.assertEqual(len(lst), 1 + 4 * 3 * len(train_ids))

    def test_repeat(self):
        self.assertEqual(repeat_list(["a", "b"], 3), ["a", "b"] * 3)

    def test_hockeyai_split(self):
        names = [f"n{i}" for i in range(100)]
        val, pool = split_hockeyai(names)
        self.assertEqual((len(val), len(pool)), (10, 90))
        self.assertFalse(set(val) & set(pool))
        self.assertEqual(split_hockeyai(names), (val, pool))

    def test_count_labels(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "images").mkdir()
            (Path(d) / "labels").mkdir()
            (Path(d) / "labels" / "a.txt").write_text("5 .1 .1 .1 .1\n3 .1 .1 .1 .1\n4 .1 .1 .1 .1\n")
            self.assertEqual(count_labels([str(Path(d) / "images" / "a.jpg")]), (1, 1, 1))


class TagTests(unittest.TestCase):
    def test_cache_names(self):
        self.assertEqual(dets_path("v1"), OUT_DIR / "v1_dets_labeled.json")
        self.assertEqual(dets_path("v1", tag="A"), OUT_DIR / "v1_dets_labeled_A.json")
        self.assertEqual(dets_path("v1", 10, 2, "A"), OUT_DIR / "v1_dets_10_2_A.json")
        self.assertEqual(dets_path("v1", 10, 2), OUT_DIR / "v1_dets_10_2.json")


if __name__ == "__main__":
    unittest.main()


class TileTests(unittest.TestCase):
    def test_resize_scale_applied(self):
        from build_puck_dataset import parse_label_boxes, resized_size
        self.assertEqual(resized_size(1920, 1080), (1280, 720))
        self.assertEqual(resized_size(1280, 720), (1280, 720))
        W, H = resized_size(1920, 1080)
        (b,) = parse_label_boxes(["5 0.5 0.5 0.01 0.02"], W, H)
        self.assertTrue(all(abs(p - q) < 1e-6 for p, q in zip(b[1:], (633.6, 352.8, 646.4, 367.2))))

    def test_puck_tile_contains_puck_with_margin(self):
        import random
        from build_puck_dataset import MARGIN, TILE, puck_tile
        rng = random.Random(0)
        for puck in [(5, 100.0, 100.0, 112.0, 113.0), (5, 1200.0, 650.0, 1212.0, 663.0), (5, 640.0, 360.0, 652.0, 372.0)]:
            for _ in range(50):
                x0, y0 = puck_tile(rng, puck, 1280, 720)
                self.assertTrue(0 <= x0 <= 1280 - TILE and 0 <= y0 <= 720 - TILE)
                if puck[1] > MARGIN and puck[2] > MARGIN and puck[3] < 1280 - MARGIN and puck[4] < 720 - MARGIN:
                    self.assertTrue(x0 + 0 <= puck[1] - MARGIN and puck[3] + MARGIN <= x0 + TILE)
                    self.assertTrue(y0 <= puck[2] - MARGIN and puck[4] + MARGIN <= y0 + TILE)

    def test_clip_and_drop_rules(self):
        from build_puck_dataset import tile_lines
        boxes = [(4, 600.0, 100.0, 700.0, 200.0),    # 40% inside (x 600-640 of 100 wide) -> exactly 0.4 kept
                 (4, 620.0, 100.0, 720.0, 200.0),    # 20% inside -> dropped
                 (5, 636.0, 300.0, 648.0, 312.0),    # puck centre (642) outside -> dropped
                 (5, 630.0, 400.0, 646.0, 412.0),    # centre 638 inside -> kept, clipped
                 (4, 700.0, 100.0, 800.0, 200.0)]    # outside
        lines = tile_lines(boxes, 0, 0)
        self.assertEqual([l.split()[0] for l in lines], ["4", "5"])
        x, w = float(lines[1].split()[1]), float(lines[1].split()[3])
        self.assertAlmostEqual(x + w / 2, 1.0, places=4)  # clipped to the right tile edge
        self.assertAlmostEqual(w, 10 / 640)

    def test_tile_origins_deterministic_two(self):
        from build_puck_dataset import tile_origins
        boxes = [(5, 300.0, 300.0, 312.0, 313.0)]
        a = tile_origins("n", boxes, 1280, 720)
        self.assertEqual(a, tile_origins("n", boxes, 1280, 720))
        self.assertEqual(len(a), 2)
        self.assertEqual(len(tile_origins("n", [], 1280, 720)), 2)
