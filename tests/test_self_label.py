import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import build_ext_dataset as ext  # noqa: E402
import self_label as s  # noqa: E402

W, FPS, N = 1000.0, 30.0, 30


def moving(n=N, conf=0.8, step=10.0):
    return [[(100 + step * f, 300.0, conf)] for f in range(n)]


def pick(dets, centre=N // 2, **kw):
    cam = [(0.0, 0.0)] * len(dets)
    return s.pick_frame(dets, W, FPS, cam, centre, **kw)


class TestAcceptance(unittest.TestCase):
    def test_clean_track_accepted_at_centre(self):
        f, di, why = pick(moving())
        self.assertEqual((f, di, why), (N // 2, 0, "ok"))

    def test_low_conf_rejected(self):
        f, _, why = pick(moving(conf=0.3))
        self.assertIsNone(f)
        self.assertEqual(why, "low_conf")

    def test_short_tracklet_rejected(self):
        dets = [[] for _ in range(N)]
        for f in range(12, 16):
            dets[f] = [(100 + 10.0 * f, 300.0, 0.8)]
        f, _, why = pick(dets, centre=14)
        self.assertIsNone(f)
        self.assertEqual(why, "short_tracklet")  # 4 frames = 0.13 s < 0.3 s
        for f in range(12, 21):  # 9 frames = 0.3 s
            dets[f] = [(100 + 10.0 * f, 300.0, 0.8)]
        self.assertEqual(pick(dets, centre=16)[2], "ok")

    def test_slow_rejected(self):
        f, _, why = pick(moving(step=2.0))  # 6 % of width/s < 10
        self.assertIsNone(f)
        self.assertEqual(why, "static")
        self.assertIsNotNone(pick(moving(step=4.0))[0])  # 12 %/s

    def test_multi_puck_rejects_burst(self):
        dets = moving()
        for f in range(10, 20):
            dets[f] = dets[f] + [(900.0 - 10.0 * f, 600.0, 0.6)]  # second moving puck far away
        f, _, why = pick(dets)
        self.assertIsNone(f)
        self.assertEqual(why, "multi_puck")
        near = moving()
        for f in range(10, 20):
            near[f] = near[f] + [(100 + 10.0 * f + 20, 300.0, 0.6)]  # 2 % away: same puck, not multi
        self.assertNotEqual(pick(near)[2], "multi_puck")

    def test_static_rejected(self):
        f, _, why = pick([[(500.0, 300.0, 0.8)] for _ in range(N)])
        self.assertIsNone(f)
        self.assertEqual(why, "static")

    def test_ambiguous_rejected_and_near_ok(self):
        dets = moving()
        dets[N // 2] = dets[N // 2] + [(100 + 10.0 * (N // 2) + 100, 300.0, 0.35)]  # 10 % of width away
        out, tls, static = s.analyse(dets, W, FPS, [(0.0, 0.0)] * N)
        self.assertEqual(s.frame_verdict(N // 2, dets, out, tls, static, W, FPS)[0], "ambiguous")
        # neighbours are clean, so the nearest usable frame wins
        f, _, _ = pick(dets)
        self.assertIsNotNone(f)
        self.assertNotEqual(f, N // 2)
        near = moving()
        near[N // 2] = near[N // 2] + [(100 + 10.0 * (N // 2) + 20, 300.0, 0.35)]  # 2 % away: not ambiguous
        self.assertEqual(pick(near)[0], N // 2)

    def test_centre_not_usable_uses_neighbour_within_window(self):
        dets = moving()
        dets[N // 2] = []
        f, _, why = pick(dets)
        self.assertEqual(why, "ok")
        self.assertEqual(abs(f - N // 2), 1)

    def test_no_neighbour_beyond_window(self):
        dets = [[] for _ in range(N)]
        for f in range(0, 8):
            dets[f] = [(100 + 10.0 * f, 300.0, 0.8)]
        f, _, why = pick(dets, centre=20)
        self.assertIsNone(f)


class TestFoldsAndTimes(unittest.TestCase):
    def test_fold_mapping_no_leak(self):
        self.assertEqual(set(s.FOLD_GAMES["A"]), {"v1", "v3", "v5"})
        self.assertEqual(set(s.FOLD_GAMES["B"]), {"v2", "v4"})
        self.assertFalse(set(s.FOLD_GAMES["A"]) & set(s.FOLD_GAMES["B"]))
        self.assertEqual(set(s.TEST_GAMES["A"]), set(s.FOLD_GAMES["B"]))
        self.assertEqual(set(s.TEST_GAMES["B"]), set(s.FOLD_GAMES["A"]))

    def test_check_fold_games(self):
        self.assertEqual(s.check_fold_games("A", []), ["v1", "v3", "v5"])
        self.assertEqual(s.check_fold_games("B", ["v4"]), ["v4"])
        with self.assertRaises(SystemExit):
            s.check_fold_games("A", ["v1", "v2"])
        with self.assertRaises(SystemExit):
            s.check_fold_games("C", [])

    def test_sample_window_skipped(self):
        times = s.burst_times(4000, 10, 1500, (600, 700))
        self.assertTrue(times)
        self.assertFalse([t for t in times if 600 - 5 - 0.5 <= t <= 700 + 5 + 0.5])
        self.assertIn(5.0, times)
        self.assertEqual(len(s.burst_times(4000, 10, 1500)), 400)

    def test_stride_under_cap_covers_game(self):
        times = s.burst_times(4000, 10, 50)
        self.assertEqual(len(times), 50)
        self.assertLess(times[0], 100)
        self.assertGreater(times[-1], 3800)
        self.assertEqual(times, sorted(times))

    def test_parse_hms(self):
        self.assertEqual(s.parse_hms("00:48:30"), 2910)


class TestMerge(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name).resolve()
        self.out = root / "self_built"
        self.bundle = root / "bundle"
        (self.bundle / "data").mkdir(parents=True)
        for fold in "AB":
            (self.bundle / "data" / f"{fold}_train.txt").write_text(f"/x/{fold}1.jpg\n/x/{fold}2.jpg\n")
            (self.bundle / "data" / f"{fold}_val.txt").write_text(f"/x/{fold}v.jpg\n")
            (self.out / fold).mkdir(parents=True)
            (self.out / f"self_{fold}_train.txt").write_text(f"{self.out}/{fold}/a.jpg\n{self.out}/{fold}/b.jpg\n")
        eo = root / "ext_built"
        eo.mkdir()
        (eo / "ext_train.txt").write_text("/e/1.jpg\n")
        (eo / "ext_val.txt").write_text("/e/v.jpg\n")
        self.ext_out = eo

    def tearDown(self):
        self.tmp.cleanup()

    def lines(self, fold):
        return (self.bundle / "data" / f"{fold}_train.txt").read_text().splitlines()

    def test_idempotent(self):
        self.assertEqual(s.merge_into(self.bundle, self.out), {"A": 2, "B": 2})
        first = self.lines("A")
        self.assertEqual(s.merge_into(self.bundle, self.out), {"A": 2, "B": 2})
        self.assertEqual(self.lines("A"), first)
        self.assertEqual(len(first), 4)

    def test_composes_with_ext_merge(self):
        ext.merge_into(self.bundle, self.ext_out)
        orig = (self.bundle / "data" / "A_train.txt.orig").read_text()
        s.merge_into(self.bundle, self.out)
        s.merge_into(self.bundle, self.out)
        self.assertEqual(self.lines("A"), ["/x/A1.jpg", "/x/A2.jpg", "/e/1.jpg", f"{self.out}/A/a.jpg", f"{self.out}/A/b.jpg"])
        self.assertEqual((self.bundle / "data" / "A_train.txt.orig").read_text(), orig)
        self.assertEqual((self.bundle / "data" / "A_val.txt").read_text(), "/e/v.jpg\n")
        # ext merge again, then self merge again: same result
        ext.merge_into(self.bundle, self.ext_out)
        s.merge_into(self.bundle, self.out)
        self.assertEqual(len(self.lines("A")), 5)

    def test_orig_created_and_self_ext_self_order(self):
        s.merge_into(self.bundle, self.out)
        orig = self.bundle / "data" / "A_train.txt.orig"
        self.assertEqual(orig.read_text(), "/x/A1.jpg\n/x/A2.jpg\n")
        ext.merge_into(self.bundle, self.ext_out)
        s.merge_into(self.bundle, self.out)
        self.assertEqual(self.lines("A"), ["/x/A1.jpg", "/x/A2.jpg", "/e/1.jpg", f"{self.out}/A/a.jpg", f"{self.out}/A/b.jpg"])
        self.assertNotIn(str(self.out), orig.read_text())

    def test_relative_lines_kept(self):
        f = self.bundle / "data" / "A_train.txt"
        f.write_text("rel/A1.jpg\n")
        s.merge_into(self.bundle, self.out)
        self.assertEqual(self.lines("A")[0], "rel/A1.jpg")

    def test_refuses_wrong_fold_stats(self):
        g = self.out / "A" / "v1"
        g.mkdir()
        (g / "stats.json").write_text('{"fold": "B"}')
        with self.assertRaises(SystemExit):
            s.merge_into(self.bundle, self.out)
        (g / "stats.json").write_text('{"fold": "A"}')
        self.assertEqual(s.merge_into(self.bundle, self.out), {"A": 2, "B": 2})

    def test_weights_match_fold(self):
        self.assertTrue(s.weights_match_fold(Path("models/ext/puck_ft_A.pt"), "A"))
        self.assertFalse(s.weights_match_fold(Path("models/ext/puck_ft_B.pt"), "A"))
        self.assertFalse(s.weights_match_fold(Path("puck_ft_AB.pt"), "A"))

    def test_sha1(self):
        p = Path(self.tmp.name) / "w.pt"
        p.write_bytes(b"abc")
        self.assertEqual(s.sha1_file(p), "a9993e364706816aba3e25717850c26c9cd0d89d")

    def test_only_built_folds(self):
        (self.out / "self_B_train.txt").unlink()
        self.assertEqual(s.merge_into(self.bundle, self.out), {"A": 2})
        self.assertEqual(len(self.lines("B")), 2)

    def test_list_images_needs_label(self):
        g = self.out / "A" / "v1"
        (g / "images").mkdir(parents=True)
        (g / "labels").mkdir()
        (g / "images" / "a.jpg").write_bytes(b"x")
        (g / "images" / "b.jpg").write_bytes(b"x")
        (g / "labels" / "a.txt").write_text("5 0.5 0.5 0.1 0.1\n")
        self.assertEqual(s.list_images(self.out, "A"), [str(g / "images" / "a.jpg")])

    def test_puck_label_line(self):
        self.assertEqual(s.puck_label_line([40, 40, 60, 50], 100, 100), "5 0.500000 0.450000 0.200000 0.100000")


if __name__ == "__main__":
    unittest.main()
