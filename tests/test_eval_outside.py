import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import eval_outside as e  # noqa: E402


class TestHash(unittest.TestCase):
    def test_dhash_and_hamming(self):
        g = np.arange(72, dtype=np.float32).reshape(8, 9)
        self.assertEqual(e.dhash_bits(g), 0)
        self.assertEqual(e.dhash_bits(g[:, ::-1].copy()), 2**64 - 1)
        self.assertEqual(e.hamming(0b1011, 0b0001), 2)

    def test_min_hamming_and_leak(self):
        pool = np.array([0, 2**64 - 1, 0b1111], dtype=np.uint64)
        self.assertEqual(e.min_hamming(0b111, pool), 1)
        self.assertEqual(e.min_hamming(2**63, pool), 1)
        self.assertTrue(e.is_leak(0b11111, pool))      # 1 from 0b1111
        self.assertFalse(e.is_leak(0xFF00FF00FF00, pool))
        self.assertEqual(e.min_hamming(5, np.array([], dtype=np.uint64)), 64)

    def test_image_dhash_size_invariant(self):
        small = np.tile(np.linspace(0, 255, 90, dtype=np.uint8), (80, 1))
        big = np.repeat(np.repeat(small, 4, axis=0), 4, axis=1)
        self.assertLessEqual(e.hamming(e.image_dhash(small), e.image_dhash(big)), 2)


class TestFlipAndPrefs(unittest.TestCase):
    def test_flip_leak(self):
        img = np.tile(np.linspace(0, 255, 90, dtype=np.uint8) ** 1, (80, 1))
        img[:, :30] //= 3
        h, hf = e.image_hashes(img)
        self.assertGreater(e.hamming(h, hf), 4)
        pool = np.array([hf], dtype=np.uint64)       # pool holds only the flipped version
        self.assertTrue(e.is_leak([h, hf], pool))
        self.assertFalse(e.is_leak(h, pool))

    def test_prefers_test_split(self):
        names = ["train/images/x_jpg.rf.a.jpg", "valid/images/x_jpg.rf.b.jpg", "test/images/x_jpg.rf.c.jpg",
                 "train/images/y_jpg.rf.a.jpg", "valid/images/y_jpg.rf.b.jpg"]
        sel = e.select_members(names)
        self.assertEqual(sel["x_jpg"]["split"], "test")
        self.assertEqual(sel["y_jpg"]["split"], "valid")


class TestMatch(unittest.TestCase):
    def test_greedy_and_radius(self):
        gts = [(100, 100, 6, 8)]  # diag 10 -> radius 15
        recs, fn = e.match_image([(0.9, 110, 100), (0.8, 101, 100), (0.2, 500, 500)], gts)
        self.assertEqual(recs, [(0.9, True), (0.8, False), (0.2, False)])
        self.assertEqual(fn, 0)
        recs, fn = e.match_image([(0.9, 130, 100)], gts)
        self.assertEqual((recs, fn), ([(0.9, False)], 1))

    def test_min_radius_8(self):
        recs, _ = e.match_image([(0.5, 107, 100)], [(100, 100, 1, 1)])
        self.assertTrue(recs[0][1])


class TestAP(unittest.TestCase):
    def test_perfect_and_empty(self):
        self.assertAlmostEqual(e.average_precision([(0.9, True), (0.8, True)], 2), 1.0)
        self.assertEqual(e.average_precision([], 3), 0.0)
        self.assertEqual(e.average_precision([(0.9, False)], 0), 0.0)

    def test_interpolated(self):
        # TP, FP, TP with 2 GT: precision 1,.5,.667; recall .5,.5,1 -> AP = .5*1 + .5*(2/3)
        self.assertAlmostEqual(e.average_precision([(0.9, True), (0.8, False), (0.7, True)], 2), 0.5 + 1 / 3)


class TestEvaluate(unittest.TestCase):
    def test_metrics(self):
        gts = {"a": [(100, 100, 6, 8)], "b": [], "c": []}
        preds = {"a": [(0.6, 100, 100)], "b": [(0.3, 50, 50)], "c": [(0.1, 5, 5)]}
        r = e.evaluate(preds, gts)
        self.assertEqual((r["images"], r["positive_images"], r["negative_images"], r["gt_pucks"]), (3, 1, 2, 1))
        self.assertEqual(r["recall@0.25"], 1.0)
        self.assertAlmostEqual(r["precision@0.25"], 0.5)
        self.assertEqual(r["precision@0.5"], 1.0)
        self.assertAlmostEqual(r["false_puck_image_rate@0.25"], 0.5)
        lo, hi = r["recall@0.25_ci95"]
        self.assertTrue(0 < lo < 1 and hi == 1.0)
        self.assertIn("R@.25", e.format_table({"m": r}))


class TestDedupAndLabels(unittest.TestCase):
    def test_select_members(self):
        names = ["train/images/x_jpg.rf.bbb.jpg", "train/images/x_jpg.rf.aaa.jpg", "train/labels/x_jpg.rf.aaa.txt",
                 "valid/images/y_jpg.rf.ddd.jpg", "data.yaml", "README.txt"]
        sel = e.select_members(names)
        self.assertEqual(sorted(sel), ["x_jpg", "y_jpg"])
        self.assertEqual(sel["x_jpg"]["stem"], "x_jpg.rf.aaa")
        self.assertEqual(sel["x_jpg"]["lbl"], "train/labels/x_jpg.rf.aaa.txt")
        self.assertNotIn("lbl", sel["y_jpg"])

    def test_unsafe_member(self):
        for bad in ("../train/images/a.jpg", "/abs/train/images/a.jpg"):
            with self.assertRaises(ValueError):
                e.select_members([bad])

    def test_class_index(self):
        self.assertEqual(e.class_index(["a", "b", "Puck"], "puck"), 2)
        self.assertEqual(e.class_index({0: "a", 7: "Puck"}, "puck"), 7)
        with self.assertRaises(ValueError):
            e.class_index(["a"], "puck")

    def test_parse_puck_labels(self):
        txt = "3 0.5 0.5 0.1 0.1\n20 0.5 0.4 0.02 0.03\n20 0.1 0.1 0.3 0.1 0.3 0.3\nbad\n"
        self.assertEqual(e.parse_puck_labels(txt, 20)[0], (0.5, 0.4, 0.02, 0.03))
        self.assertEqual(len(e.parse_puck_labels(txt, 20)), 2)

    def test_parse_weights(self):
        self.assertEqual(e.parse_weights(["a=/x/y.pt"]), {"a": "/x/y.pt"})
        with self.assertRaises(ValueError):
            e.parse_weights(["nope"])


if __name__ == "__main__":
    unittest.main()
