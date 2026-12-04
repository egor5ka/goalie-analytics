"""Tests for src/puck_track.py and the frame matcher in src/puck_detect.py (synthetic data only)."""

import random
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import puck_detect  # noqa: E402
import puck_track as pt  # noqa: E402

W, FPS = 1280, 30
CHAIN = pt.TrackParams(algo="chain")


def line_dets(n, skip=(), conf=0.6, seed=1):
    rng = random.Random(seed)
    dets = []
    for f in range(n):
        fd = []
        if f not in skip:
            fd.append((100 + 5 * f + rng.uniform(-1, 1), 300 + 2 * f + rng.uniform(-1, 1), conf))
        fd.append((900.0, 100.0, 0.3))  # static false detection
        if rng.random() < 0.3:
            fd.append((rng.uniform(0, W), rng.uniform(0, 700), rng.uniform(0.1, 0.2)))
        dets.append(fd)
    return dets


class TrackTest(unittest.TestCase):
    def test_follows_puck_rejects_false(self):
        out = pt.track(line_dets(60), W, FPS, None, CHAIN)
        for f, (x, y, st) in enumerate(out):
            self.assertEqual(st, "detected")
            self.assertLess(abs(x - (100 + 5 * f)), 3)
            self.assertLess(abs(y - (300 + 2 * f)), 3)

    def test_short_gap_filled_long_gap_lost(self):
        _, _, _, max_fill = pt.params(W, FPS)
        p = pt.TrackParams(algo="chain", max_fill_s=0.4)  # cap 12 frames
        short = set(range(20, 20 + 10))
        out = pt.track(line_dets(60, skip=short), W, FPS, None, p)
        for f in short:
            self.assertEqual(out[f][2], "filled")
            self.assertLess(abs(out[f][0] - (100 + 5 * f)), 3)
        long_ = set(range(20, 20 + max_fill + 5))
        out = pt.track(line_dets(70, skip=long_), W, FPS, None, p)
        mid = 20 + max_fill // 2 + 2
        self.assertEqual(out[mid][2], "lost")
        self.assertIsNone(out[mid][0])

    def _tl(self, f0, f1, x, conf):
        t = pt.Tracklet()
        for f in range(f0, f1):
            t.add(f, x, 100.0, conf)
        return t

    def test_jump_penalty(self):
        P3 = pt.TrackParams(algo="chain", score_offset=0.3)
        a = self._tl(0, 10, 100.0, 1.0)
        weak = self._tl(12, 15, 1000.0, 0.4)  # score 0.3 < penalty
        strong = self._tl(12, 15, 1000.0, 0.8)  # score 1.5 > penalty
        near = self._tl(12, 15, 110.0, 0.4)  # plausible link, no penalty, score > 0
        self.assertEqual(pt.select_tracklets([a, weak], W, FPS, P3), [a])
        self.assertEqual(pt.select_tracklets([a, strong], W, FPS, P3), [a, strong])
        self.assertEqual(pt.select_tracklets([a, near], W, FPS, P3), [a, near])

    def test_offset_score_prefers_short_confident(self):
        P3 = pt.TrackParams(algo="chain", score_offset=0.3)
        long_weak = self._tl(0, 30, 100.0, 0.3)  # score 0
        short_strong = self._tl(10, 14, 100.0, 0.7)  # score 1.6
        self.assertEqual(long_weak.score(0.3), 0.0)
        self.assertAlmostEqual(long_weak.score(0.1), 30 * 0.2)
        self.assertEqual(pt.select_tracklets([long_weak, short_strong], W, FPS, P3), [short_strong])

    def _drift_dets(self, n=40):
        dets = []
        for f in range(n):
            dets.append([(100 + 3.0 * f, 500.0, 0.8),  # drifts with the camera: static in the world
                         (100 + 10.0 * f, 200.0, 0.6)])  # real puck
        return dets

    def test_static_penalty_uses_camera_shift(self):
        dets = self._drift_dets()
        cam = [(0.0, 0.0)] + [(3.0, 0.0)] * (len(dets) - 1)
        no_cam = pt.track(dets, W, FPS, None, CHAIN)
        self.assertEqual(no_cam[20][1], 500.0)  # not penalized: the false object wins
        with_cam = pt.track(dets, W, FPS, cam, CHAIN)
        self.assertEqual(with_cam[20][1], 200.0)  # penalized: the moving puck wins
        self.assertAlmostEqual(with_cam[20][0], 300.0)

    def test_world_speed(self):
        t = self._tl(0, 10, 100.0, 0.5)
        cum = [(0.0, 0.0)] * 10
        self.assertEqual(pt.world_speed(t, cum, W, FPS), 0.0)
        t2 = pt.Tracklet()
        for f in range(10):
            t2.add(f, 100.0 + 12.8 * f, 50.0, 0.5)
        self.assertAlmostEqual(pt.world_speed(t2, cum, W, FPS), 100 * 12.8 * 9 / W / (10 / FPS))

    def test_min_mean_conf_gate(self):
        def const(conf):
            return [[(100 + 8.0 * f, 300.0, conf)] for f in range(30)]
        self.assertTrue(all(o[2] == "lost" for o in pt.track(const(0.25), W, FPS, None, CHAIN)))
        self.assertTrue(all(o[2] == "detected" for o in pt.track(const(0.4), W, FPS, None, CHAIN)))

    def test_params_thread_through(self):
        def const(conf):
            return [[(100 + 8.0 * f, 300.0, conf)] for f in range(30)]
        self.assertTrue(all(o[2] == "detected" for o in pt.track(const(0.25), W, FPS, None, pt.TrackParams(algo="chain", min_mean_conf=0.2))))
        self.assertTrue(all(o[2] == "lost" for o in pt.track(const(0.4), W, FPS, None, pt.TrackParams(algo="chain", min_mean_conf=0.5))))
        # score_offset: long weak tracklet vs short stronger one (overlapping)
        long_weak, short = self._tl(0, 30, 100.0, 0.25), self._tl(10, 13, 100.0, 0.35)
        self.assertEqual(pt.select_tracklets([long_weak, short], W, FPS, pt.TrackParams(algo="chain", score_offset=0.1)), [long_weak])
        self.assertEqual(pt.select_tracklets([long_weak, short], W, FPS, pt.TrackParams(algo="chain", score_offset=0.3)), [short])
        # static params
        dets = self._drift_dets()
        cam = [(0.0, 0.0)] + [(3.0, 0.0)] * (len(dets) - 1)
        off = pt.track(dets, W, FPS, cam, pt.TrackParams(algo="chain", static_weight=1.0))
        self.assertEqual(off[20][1], 500.0)

    def test_filter_before_selection(self):
        # a weak long tracklet that overlaps a stronger short one must not block it: with the mean-conf
        # filter applied first, selection only sees the strong short tracklet
        strong = set(range(15, 20))
        dets = [[(100 + 8.0 * f, 300.0, 0.26)] + ([(100 + 8.0 * f, 600.0, 0.9)] if f in strong else []) for f in range(40)]
        out = pt.track(dets, W, FPS, None, pt.TrackParams(algo="chain", score_offset=0.1, min_mean_conf=0.5))
        self.assertEqual([f for f, o in enumerate(out) if o[2] != "lost"], list(range(15, 20)))
        out = pt.track(dets, W, FPS, None, pt.TrackParams(algo="chain", score_offset=0.1, min_mean_conf=0.0))
        self.assertTrue(all(o[1] == 300.0 for o in out[:12]))  # weak chain wins and keeps frames 0..14

    def test_fill_cap(self):
        skip = {20, 21, 22, 23}  # 4 missing -> gap 5 frames
        dets = line_dets(60, skip=skip)
        self.assertTrue(all(pt.track(dets, W, FPS, None, pt.TrackParams(algo="chain", max_fill_s=0.1))[f][2] == "lost" for f in skip))
        self.assertTrue(all(pt.track(dets, W, FPS, None, pt.TrackParams(algo="chain", max_fill_s=0.2))[f][2] == "filled" for f in skip))

    def test_override_conf_replaces_fill(self):
        # X (conf 0.48) is nearer to lane B (weak, loses the chain) than to lane A, so B takes it; A's fill at
        # frame 30 is then replaced by X, which is within the gate of the fill point (250, 360).
        dets = [[(100.0 + 5 * f, 300.0 + 2 * f, 0.9)] * (f != 30) + [(100.0 + 5 * f, 330.0 + 2 * f, 0.3)] * (f != 30)
                for f in range(60)]
        dets[30] = [(250.0, 380.0, 0.48)]
        p = pt.TrackParams(algo="chain", max_fill_s=0.2, override_conf=0.45)
        self.assertEqual(pt.track(dets, W, FPS, None, p)[30], (250.0, 380.0, "detected"))
        out = pt.track(dets, W, FPS, None, pt.TrackParams(algo="chain", max_fill_s=0.2, override_conf=0.9))
        self.assertEqual(out[30][2], "filled")

    def test_far_strong_detection_does_not_replace_fill(self):
        dets = line_dets(60, skip={30})
        dets[30].append((400.0, 50.0, 0.48))  # far off the track
        out = pt.track(dets, W, FPS, None, pt.TrackParams(algo="chain", max_fill_s=0.2, override_conf=0.45))
        self.assertEqual(out[30][2], "filled")
        self.assertLess(abs(out[30][0] - 250), 3)

    def test_fallback_conf(self):
        dets = [[] for _ in range(30)]
        dets[10] = [(50.0, 60.0, 0.35), (70.0, 80.0, 0.45)]
        dets[11] = [(50.0, 60.0, 0.2)]
        self.assertEqual(pt.track(dets, W, FPS, None, CHAIN)[10][2], "lost")
        out = pt.track(dets, W, FPS, None, pt.TrackParams(algo="chain", fallback_conf=0.4))
        self.assertEqual(out[10], (70.0, 80.0, "detected"))
        self.assertEqual(out[11][2], "lost")

    def test_optimal_association_beats_greedy(self):
        # greedy takes the closest pair (T2-dA, 4 px) and strands T1 on dB (16 px); optimal swaps both to 6 px
        dets = [[(0.0, 0.0, 0.9), (10.0, 0.0, 0.9)], [(6.0, 0.0, 0.9), (16.0, 0.0, 0.9)]]
        tls = sorted(pt.build_tracklets(dets, W, FPS), key=lambda t: t.xs[0])
        self.assertEqual([t.xs for t in tls], [[0.0, 6.0], [10.0, 16.0]])

    def test_ungated_pair_not_assigned(self):
        dets = [[(0.0, 0.0, 0.9)], [(900.0, 0.0, 0.9)]]
        tls = pt.build_tracklets(dets, W, FPS)
        self.assertEqual(sorted(len(t.fs) for t in tls), [1, 1])

    def test_raw_best(self):
        out = pt.raw_best([[(1, 1, 0.3), (2, 2, 0.9)], [(3, 3, 0.2)], []])
        self.assertEqual(out[0][:2], (2, 2))
        self.assertEqual(out[1][2], "lost")
        self.assertEqual(out[2][2], "lost")

    def test_hit_rule(self):
        self.assertTrue(pt.is_hit((105.0, 100.0, "detected"), (100, 100), 1280))  # 5 px <= 10
        self.assertFalse(pt.is_hit((115.0, 100.0, "detected"), (100, 100), 1280))
        self.assertTrue(pt.is_hit((115.0, 100.0, "detected"), (100, 100), 3000))  # 0.006*3000 = 18
        self.assertFalse(pt.is_hit((None, None, "lost"), (100, 100), 1280))


VIT = pt.TrackParams(algo="viterbi")


def vit(dets, fps=FPS, cam=None, p=VIT):
    return pt.track(dets, W, fps, cam, p)


def pts(n, x0=100.0, y0=300.0, vx=5.0, vy=2.0, conf=0.6, skip=()):
    return [[] if f in skip else [(x0 + vx * f, y0 + vy * f, conf)] for f in range(n)]


def merge(*tracks):
    return [sum((t[f] for t in tracks), []) for f in range(len(tracks[0]))]


class ViterbiTest(unittest.TestCase):
    def test_weak_puck_with_static_and_clutter(self):
        rng = random.Random(3)
        dets = pts(60, conf=0.28)
        for fd in dets:
            fd.append((900.0, 100.0, 0.3))
            if rng.random() < 0.5:
                fd.append((rng.uniform(0, W), rng.uniform(0, 700), rng.uniform(0.1, 0.2)))
        out = vit(dets, cam=[(0.0, 0.0)] * 60)
        for f, (x, y, st) in enumerate(out):
            self.assertEqual(st, "detected")
            self.assertLess(abs(x - (100 + 5 * f)), 3)
            self.assertLess(abs(y - (300 + 2 * f)), 3)

    def test_single_lost_three_linked_detected(self):
        self.assertEqual([o[2] for o in vit([[(100.0, 100.0, 0.9)]])], ["lost"])
        out = vit(pts(3, conf=0.9))
        self.assertEqual([o[2] for o in out], ["detected"] * 3)

    def test_crossing_tracks(self):
        right = pts(60, 100.0, 300.0, 6.0, 0.0, 0.4)
        left = pts(60, 100.0 + 6 * 59, 300.0, -6.0, 0.0, 0.3)
        out = vit(merge(right, left))
        xs = [o[0] for o in out]
        self.assertTrue(all(o[2] == "detected" for o in out))
        self.assertTrue(all(b > a for a, b in zip(xs, xs[1:])))
        self.assertLess(max(b - a for a, b in zip(xs, xs[1:])), 7)

    def test_gaps(self):
        dets = pts(60, skip=set(range(20, 23)) | set(range(40, 50)))
        out = vit(dets)
        for f in range(20, 23):
            self.assertEqual(out[f][2], "filled")
            self.assertLess(abs(out[f][0] - (100 + 5 * f)), 1)
            self.assertLess(abs(out[f][1] - (300 + 2 * f)), 1)
        for f in range(40, 50):
            self.assertEqual(out[f][2], "lost")
            self.assertIsNone(out[f][0])

    def test_gap_beyond_fill_cap_still_links(self):
        dets = pts(29, conf=0.5, skip=set(range(20, 27)))  # 7 missing, gap 8 <= G=9, > fill cap 5
        out = vit(dets)
        self.assertEqual([o[2] for o in out[20:27]], ["lost"] * 7)
        self.assertEqual([o[2] for o in out[27:29]], ["detected"] * 2)  # 2 x 0.5 < entry cost: only via the link

    def test_static_world_object_with_camera(self):
        dets = [[(600.0 + 3 * f, 300.0, 0.45)] for f in range(60)]
        out = vit(dets, cam=[(3.0, 0.0)] * 60)
        self.assertTrue(all(o[2] == "lost" for o in out))
        out = vit(dets, cam=None)
        self.assertTrue(all(o[2] == "detected" for o in out))

    def test_velocity_reversal(self):
        dets = [[(100.0 + 5 * min(f, 60 - f), 300.0, 0.6)] for f in range(60)]
        self.assertTrue(all(o[2] == "detected" for o in vit(dets)))

    def test_fps_invariant(self):
        def frac(fps):
            n = 2 * fps
            dets = [[(100.0 + 150.0 * f / fps, 300.0 + 60.0 * f / fps, 0.5)] for f in range(n)]
            return sum(o[2] == "detected" for o in vit(dets, fps=fps)) / n

        self.assertEqual(frac(30), frac(60))
        self.assertEqual(frac(30), 1.0)

    def test_detected_coordinates_exact(self):
        rng = random.Random(5)
        dets = [[(rng.uniform(0, W), rng.uniform(0, 700), rng.uniform(0.1, 0.9)) for _ in range(3)] for _ in range(80)]
        dets[10:20] = pts(10, 100.1234567, 200.7654321, 3.3, 1.1, 0.8)
        out = vit(dets, cam=[(0.5, 0.0)] * 80)
        n = 0
        for fd, (x, y, st) in zip(dets, out):
            if st == "detected":
                n += 1
                self.assertIn((x, y), [(d[0], d[1]) for d in fd])
        self.assertGreater(n, 0)

    def test_empty(self):
        self.assertEqual(vit([]), [])
        self.assertEqual(vit([[] for _ in range(5)]), [(None, None, "lost")] * 5)

    def test_params(self):
        p = pt.parse_params('{"algo":"viterbi","v_entry":6}')
        self.assertEqual((p.algo, p.v_entry), ("viterbi", 6))
        with self.assertRaises(SystemExit):
            pt.parse_params('{"algo":"nope"}')
        with self.assertRaises(SystemExit):
            pt.track([[]], W, FPS, None, pt.TrackParams(algo="nope"))
        self.assertEqual(pt.DEFAULT_PARAMS.algo, "viterbi")
        self.assertEqual(pt.parse_params('{"algo":"chain"}').algo, "chain")

    def test_grids(self):
        self.assertEqual(len(pt.grid_params("viterbi")), 6)
        self.assertEqual(len(pt.grid_params("viterbi", True)), 60)
        self.assertTrue(all(g.algo == "viterbi" for g in pt.grid_params("viterbi")))
        self.assertTrue(all(g.algo == "chain" for g in pt.grid_params()))

    def test_fill_boundary_30fps(self):
        for missing, state in ((4, "filled"), (5, "lost")):  # cap = int(0.15*30 + 0.5) = 5 -> gap 5 fills, gap 6 does not
            out = vit(pts(60, skip=set(range(20, 20 + missing))))
            self.assertEqual({o[2] for o in out[20:20 + missing]}, {state})
            self.assertEqual(out[19][2], "detected")
            self.assertEqual(out[20 + missing][2], "detected")

    def test_fill_boundary_50fps(self):
        def traj(skip):
            return [[] if f in skip else [(100.0 + 3 * f, 300.0 + f, 0.6)] for f in range(100)]

        for missing, state in ((7, "filled"), (8, "lost")):  # cap = int(0.15*50 + 0.5) = 8
            out = vit(traj(set(range(40, 40 + missing))), fps=50)
            self.assertEqual({o[2] for o in out[40:40 + missing]}, {state})
        out = vit(traj(set()), fps=50)
        self.assertTrue(all(o[2] == "detected" for o in out))

    def _shot(self, fps):
        m = fps // 30  # frames per 30 fps frame
        slow, fast = 0.5 * W / 100 / m, 4.5 * W / 100 / m
        xs = [100.0 + slow * f for f in range(20 * m)]
        for _ in range(7 * m):
            xs.append(xs[-1] + fast)
        return [[(x, 300.0, 0.38)] for x in xs]

    def test_shot_detected(self):
        for fps in (30, 60):
            out = vit(self._shot(fps), fps=fps)
            self.assertNotIn("lost", [o[2] for o in out], fps)
            # the optimum may skip one detection to pay the maneuver cost once; it is then interpolated
            self.assertLessEqual(sum(o[2] == "filled" for o in out), 1, fps)
            self.assertTrue(all(o[2] == "detected" for o in out[-6:]), fps)

    def test_static_flags_window_clipping(self):
        def world(n, last):  # one fixed detection in frames 0..last
            return [[(100.0, 100.0)] if f <= last else [] for f in range(n)]

        # window = +-30 frames at 30 fps, clipped at frame 0: 30 other frames, need >= 15 with a detection nearby
        self.assertTrue(pt.static_flags(world(100, 15), W, 30)[0][0])
        self.assertFalse(pt.static_flags(world(100, 14), W, 30)[0][0])
        # frame at the end: window clipped to 69..99
        w = [[(100.0, 100.0)] if f >= 70 else [] for f in range(100)]
        self.assertTrue(pt.static_flags(w, W, 30)[99][0])
        # n shorter than the window: 4 other frames, all with a detection
        self.assertEqual(pt.static_flags(world(5, 4), W, 30), [[True]] * 5)
        self.assertEqual(pt.static_flags([[(1.0, 1.0)]], W, 30), [[False]])  # no other frames

    def test_nopuck_wins_ties(self):
        p = pt.TrackParams(algo="viterbi", v_entry=0.0, v_theta=0.25)
        self.assertEqual(vit([[(100.0, 100.0, 0.25)]], p=p), [(None, None, "lost")])
        self.assertEqual(vit([[(100.0, 100.0, 0.26)]], p=p)[0][2], "detected")

    def test_fps_scale_flag_runs(self):
        p = pt.TrackParams(algo="viterbi", v_fps_scale=True)
        self.assertTrue(all(o[2] == "detected" for o in vit(pts(60, conf=0.9), fps=60, p=p)))

    def test_speed(self):
        import time

        rng = random.Random(0)
        dets = [[(100.0 + 0.3 * f, 300.0, 0.5), (rng.uniform(0, W), rng.uniform(0, 700), 0.3)] for f in range(10000)]
        t0 = time.time()
        vit(dets, cam=[(0.1, 0.0)] * 10000)
        self.assertLess(time.time() - t0, 20)  # generous: smoke test against quadratic blow-up


class StatsTest(unittest.TestCase):
    def test_wilson(self):
        lo, hi = pt.wilson(39, 53)
        self.assertAlmostEqual(lo, 0.6042, places=3)
        self.assertAlmostEqual(hi, 0.8356, places=3)
        self.assertEqual(pt.wilson(0, 0), (0.0, 1.0))
        self.assertEqual(pt.wilson(10, 10)[1], 1.0)

    def test_mcnemar(self):
        self.assertEqual(pt.mcnemar_p(0, 0), 1.0)
        self.assertAlmostEqual(pt.mcnemar_p(5, 5), 1.0)
        self.assertAlmostEqual(pt.mcnemar_p(0, 5), 2 / 32)
        self.assertAlmostEqual(pt.mcnemar_p(1, 6), 2 * 8 / 128)

    def test_compare_pairing(self):
        def rec(v, f, vis, hit, out):
            return {"vid": v, "frame": f, "visible": vis, "trk_hit": hit, "trk_out": out}
        a = {("v1", "a"): rec("v1", "a", True, True, True), ("v1", "b"): rec("v1", "b", True, False, True),
             ("v1", "c"): rec("v1", "c", False, False, True), ("v1", "only_a"): rec("v1", "only_a", True, True, True)}
        b = {("v1", "a"): rec("v1", "a", True, False, True), ("v1", "b"): rec("v1", "b", True, False, False),
             ("v1", "c"): rec("v1", "c", False, False, False)}
        n, x, y, _ = pt.paired(a, b, True, "trk_hit")
        self.assertEqual((n, x, y), (2, 1, 0))
        n, x, y, _ = pt.paired(a, b, False, "trk_out")
        self.assertEqual((n, x, y), (1, 1, 0))

    def test_logo_selection(self):
        # three grid points; point 1 best on g1,g2 but terrible on g3; point 2 best on g3 only
        table = {"g1": [(5, 0), (8, 0), (6, 0)], "g2": [(5, 0), (8, 0), (6, 0)], "g3": [(2, 0), (0, 5), (9, 0)]}
        self.assertEqual(pt.logo(table), {"g1": 2, "g2": 2, "g3": 1})
        self.assertEqual(pt.pick(table, ["g1", "g2", "g3"]), 2)
        # ties: fewer false first, then earlier index
        tie = {"g1": [(4, 2), (3, 0), (3, 0)]}
        self.assertEqual(pt.pick(tie, ["g1"]), 1)  # 3.0 vs 3.0 -> fewer false -> earliest of equals
        self.assertEqual(pt.pick({"g": [(2, 0), (2, 0)]}, ["g"]), 0)

    def test_parse_params_and_folds(self):
        self.assertEqual(pt.parse_params('{"score_offset":0.15}').score_offset, 0.15)
        self.assertEqual(pt.parse_params(None), pt.DEFAULT_PARAMS)
        with self.assertRaises(SystemExit):
            pt.parse_params('{"nope":1}')
        self.assertEqual(pt.parse_folds(["extB=v1,v3", "extA=v2"]), [("v1", "extB"), ("v3", "extB"), ("v2", "extA")])

    def test_half_window_consistency(self):
        self.assertEqual(pt.common_half_window({"v1": 3.0, "v2": 3.0}), 3.0)
        with self.assertRaises(SystemExit):
            pt.common_half_window({"v1": 3.0, "v2": 1.0})

    def test_compare_refuses_different_windows(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            for name, extra in (("a.json", {}), ("b.json", {"half_window_s": 3.0})):
                (Path(d) / name).write_text(json.dumps({"records": [], **extra}))
            with self.assertRaises(SystemExit):
                pt.cmd_compare([str(Path(d) / "a.json"), str(Path(d) / "b.json")])

    def test_wrong_count(self):
        def rec(vis, hit, out):
            return {"visible": vis, "raw_hit": False, "raw_out": False, "trk_hit": hit, "trk_out": out, "trk_px": 50.0 if out else None}
        st = pt.stats([rec(True, True, True), rec(True, False, True), rec(True, False, False), rec(False, False, True)])
        self.assertEqual((st["wrong"], st["trk_false"], st["neg"]), (1, 1, 1))

    def test_stats_and_summary(self):
        def rec(v, fmt, vis, px, out):
            return {"vid": v, "format": fmt, "visible": vis, "raw_hit": False, "raw_out": False,
                    "trk_hit": vis and px is not None and px <= 10, "trk_out": out, "trk_px": px}
        recs = [rec("v1", "broadcast", True, 3.0, True), rec("v1", "broadcast", True, 30.0, True),
                rec("v2", "tracking", False, None, True), rec("v2", "tracking", True, None, False)]
        s = pt.summarize(recs)
        self.assertEqual(s["v1"]["trk_hit"], 1)
        self.assertEqual((s["v1"]["trk_5px"], s["v1"]["trk_40px"]), (1, 2))
        self.assertEqual((s["v2"]["neg"], s["v2"]["trk_false"]), (1, 1))
        self.assertEqual((s["TOTAL"]["n"], s["fmt:broadcast"]["n"]), (3, 2))


class HalfWindowTest(unittest.TestCase):
    def test_missing_key_is_one_second(self):
        self.assertEqual(puck_detect.half_window_of({}), 1.0)
        self.assertEqual(puck_detect.half_window_of({"half_window_s": 3.0}), 3.0)

    def test_rebuild_and_base_mismatch(self):
        chk = puck_detect.check_half_window
        old, new = {"windows": []}, {"windows": [], "half_window_s": 3.0}
        self.assertEqual(chk("v1", "o.json", old, None, "", 3.0), (None, None))  # rebuild
        self.assertEqual(chk("v1", "o.json", new, None, "", 3.0), (new, None))  # keep
        self.assertEqual(chk("v1", "o.json", None, None, "", 3.0), (None, None))
        # tagged run: untagged base built with another half window -> error that says how to rebuild
        data, err = chk("v1", "o_A.json", new, old, "o.json", 3.0)
        self.assertIn("--half-window 3", err)
        self.assertEqual(chk("v1", "o_A.json", new, new, "o.json", 3.0), (new, None))
        self.assertEqual(chk("v1", "o_A.json", old, new, "o.json", 3.0), (None, None))  # tagged cache stale


class CamOverlapTest(unittest.TestCase):
    def test_existing_cam_not_overwritten(self):
        class Cap:
            def set(self, *_):
                pass

            def read(self):
                return True, np.random.default_rng(0).integers(0, 255, (48, 64, 3), dtype=np.uint8)

        cam = {"3": [9, 9, 9]}
        puck_detect.detect_range(Cap(), None, 2, 6, {}, cam, 64)
        self.assertEqual(cam["3"], [9, 9, 9])
        self.assertEqual(sorted(cam), ["2", "3", "4", "5"])


class MatchTest(unittest.TestCase):
    def test_pick_closest(self):
        rng = np.random.default_rng(0)
        ref = rng.integers(0, 255, (9, 16), dtype=np.uint8)
        noisy = np.clip(ref.astype(int) + 3, 0, 255).astype(np.uint8)
        other = rng.integers(0, 255, (9, 16), dtype=np.uint8)
        self.assertEqual(puck_detect.pick_closest(ref, [(10, other), (11, noisy), (12, 255 - ref)]), 11)

    def test_cam_shift_known_shift(self):
        rng = np.random.default_rng(0)
        import cv2

        img = cv2.GaussianBlur(rng.random((240, 320)).astype(np.float32), (0, 0), 2)
        cur = np.roll(img, (3, 7), axis=(0, 1))  # dy=3, dx=7
        dx, dy, resp = puck_detect.cam_shift(img, cur, 320)
        self.assertLess(abs(dx - 7), 1)
        self.assertLess(abs(dy - 3), 1)
        self.assertGreater(resp, 0.1)
        dx2, _, _ = puck_detect.cam_shift(img, cur, 640)  # scaled to full width
        self.assertLess(abs(dx2 - 14), 2)

    def test_jpg_index(self):
        self.assertEqual(puck_detect.jpg_index("v4_00012.jpg"), 12)


if __name__ == "__main__":
    unittest.main()
