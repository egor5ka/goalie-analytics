"""Puck tracker over cached detections, with hand-label evaluation and an overlay renderer.

Turns per-frame puck detections (from puck_detect.py) into one track: per frame an (x, y) and a state of
"detected", "filled" (interpolated) or "lost". Two algorithms are selectable with TrackParams.algo: a
frame-level Viterbi path (default, see track_viterbi) and a tracklet chain (see track). `eval` scores the
tracker against hand labels, `compare` runs a paired test of two eval files, `tune` grid-searches
parameters with leave-one-game-out, and `render` writes an overlay clip.

Usage:
  puck_track.py eval [ids] [--tag TAG] | --fold TAG=ids ... [--name NAME] [--params JSON]
  puck_track.py compare A.json B.json
  puck_track.py tune --fold TAG=ids ... [--name NAME] [--algo chain|viterbi] [--wide]
  puck_track.py render <id> --start S --seconds N [--params JSON]

--fold TAG=ids reads <id>_dets_labeled_<TAG>.json, so each game is scored with the model that did not
train on it. eval writes puck_track_eval_<name>.json (tracker vs raw best detection per game, per format
and in total, with Wilson CIs), tune writes puck_track_tune_<name>.json, and render needs
<id>_dets_<S>_<N>.json from puck_detect.py.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import subprocess
import sys
from bisect import bisect_left
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import ROOT, clip_path, load_sources

OUT_DIR = ROOT / "reports" / "feasibility"
DET_CONF = 0.10
RAW_CONF = 0.25
JUMP_PENALTY = 1.0
MIN_TRACKLET_DETS = 3
STRONG_CONF = 0.5
SCORE_OFFSET = 0.05
STATIC_SPEED = 5.0  # % of frame width per second
STATIC_WEIGHT = 0.25
MIN_MEAN_CONF = 0.3
OUT_H = 720
MAX_MB = 30
BIG = 1e9  # assignment cost of an ungated pair
V_GAP_S = 0.3  # viterbi: longest link between two detections
V_MISS = 0.1  # viterbi: cost per skipped frame (at 30 fps)
V_VMAX = 7.0  # viterbi: max step speed, % width per frame at 30 fps
V_GATE = 3.0  # viterbi: reject a link whose prediction error exceeds V_GATE sigmas
V_TOPK = 8  # viterbi: candidates kept per frame
V_MANEUVER = 2.5  # viterbi: fixed cost of a link that fails the gate (shot, deflection); velocity resets
V_ALPHA = 0.5  # viterbi: velocity smoothing (weight of the old velocity)
V_STATIC_H_S = 1.0  # viterbi static flag: half window (s)
V_STATIC_R = 1.0  # viterbi static flag: radius, % width
V_STATIC_FRAC = 0.5  # viterbi static flag: fraction of window frames with a detection nearby
ALGOS = ("chain", "viterbi")


@dataclass(frozen=True)
class TrackParams:
    det_conf: float = DET_CONF
    score_offset: float = SCORE_OFFSET
    min_mean_conf: float = MIN_MEAN_CONF
    static_speed: float = STATIC_SPEED
    static_weight: float = STATIC_WEIGHT
    max_fill_s: float = 0.1  # cap for gap fills, inside a tracklet and between linked tracklets
    override_conf: float = 0.5  # a fill is replaced by a detection >= this that is plausibly on the track
    fallback_conf: float | None = 0.5  # lost frames with a detection >= this output it (None = off)
    algo: str = "viterbi"  # "viterbi" or "chain"; the v_* fields apply to viterbi only, which ignores override/fallback_conf
    v_theta: float = 0.25  # conf at which a detection is neutral (emission 0)
    v_entry: float = 8.0  # cost of starting a track
    v_sigma: float = 1.0  # prediction tolerance, % width
    v_fill_s: float = 0.15  # longest interpolated gap
    v_static: float = 1.0  # emission penalty of a world-static detection (needs cam)
    v_fps_scale: bool = False  # scale emissions and v_static by 30/fps (v_entry stays in 30 fps units)


DEFAULT_PARAMS = TrackParams()

Det = tuple[float, float, float]
Out = tuple[float | None, float | None, str]


@dataclass
class Tracklet:
    fs: list[int] = field(default_factory=list)
    xs: list[float] = field(default_factory=list)
    ys: list[float] = field(default_factory=list)
    cs: list[float] = field(default_factory=list)
    weight: float = 1.0

    def add(self, f: int, x: float, y: float, c: float) -> None:
        self.fs.append(f)
        self.xs.append(x)
        self.ys.append(y)
        self.cs.append(c)

    @property
    def start(self) -> int:
        return self.fs[0]

    @property
    def end(self) -> int:
        return self.fs[-1]

    def score(self, offset: float = SCORE_OFFSET) -> float:
        return self.weight * sum(c - offset for c in self.cs)

    @property
    def mean_conf(self) -> float:
        return sum(self.cs) / len(self.cs)


def params(width: float, fps: float) -> tuple[float, float, int, int]:
    """(gate radius per frame R, extra tolerance, MAX_GAP, MAX_FILL)."""
    r = max(0.04 * width * 30 / fps, 0.01 * width)
    return r, 0.01 * width, max(1, round(0.3 * fps)), max(1, round(0.5 * fps))


def raw_best(dets: list[list[Det]], conf: float = RAW_CONF) -> list[Out]:
    """Baseline: highest-confidence puck detection per frame (>= conf), else lost."""
    out: list[Out] = []
    for fd in dets:
        c = [d for d in fd if d[2] >= conf]
        if c:
            b = max(c, key=lambda d: d[2])
            out.append((b[0], b[1], "detected"))
        else:
            out.append((None, None, "lost"))
    return out


def build_tracklets(dets: list[list[Det]], width: float, fps: float) -> list[Tracklet]:
    r, tol, max_gap, _ = params(width, fps)
    live: list[Tracklet] = []
    done: list[Tracklet] = []
    for f, fd in enumerate(dets):
        still = []
        for t in live:
            (still if f - t.end <= max_gap else done).append(t)
        live = still
        used_d: set[int] = set()
        if live and fd:
            cost = np.full((len(live), len(fd)), BIG)
            for ti, t in enumerate(live):
                gap = f - t.end
                vx = vy = 0.0
                if len(t.fs) >= 2:
                    dt = t.fs[-1] - t.fs[-2]
                    vx, vy = (t.xs[-1] - t.xs[-2]) / dt, (t.ys[-1] - t.ys[-2]) / dt
                px, py = t.xs[-1] + vx * gap, t.ys[-1] + vy * gap
                for di, d in enumerate(fd):
                    dist = math.hypot(d[0] - px, d[1] - py)
                    if dist <= r * gap + tol:
                        cost[ti, di] = dist
            for ti, di in zip(*linear_sum_assignment(cost)):
                if cost[ti, di] < BIG:  # ungated pairs are never assigned
                    used_d.add(int(di))
                    live[ti].add(f, *fd[di])
        for di, d in enumerate(fd):
            if di not in used_d:
                t = Tracklet()
                t.add(f, *d)
                live.append(t)
    done.extend(live)
    return [t for t in done if len(t.fs) >= MIN_TRACKLET_DETS or max(t.cs) >= STRONG_CONF]


def world_speed(t: Tracklet, cum: list[tuple[float, float]], width: float, fps: float) -> float:
    """Tracklet speed in % of width per second after removing the cumulative camera shift."""
    pts = [(x - cum[f][0], y - cum[f][1]) for f, x, y in zip(t.fs, t.xs, t.ys)]
    path = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
    return 100 * path / width / ((t.end - t.start + 1) / fps)


def apply_static_penalty(tls: list[Tracklet], cam: list[tuple[float, float]], width: float, fps: float,
                         p: TrackParams = DEFAULT_PARAMS) -> None:
    cum: list[tuple[float, float]] = []
    cx = cy = 0.0
    for dx, dy in cam:
        cx, cy = cx + dx, cy + dy
        cum.append((cx, cy))
    for t in tls:
        if world_speed(t, cum, width, fps) < p.static_speed:
            t.weight = p.static_weight


def link_plausible(a: Tracklet, b: Tracklet, width: float, fps: float) -> bool:
    """Can b follow a: frame gap <= MAX_FILL and the jump is within the gate."""
    r, tol, _, max_fill = params(width, fps)
    gap = b.start - a.end
    if gap > max_fill:
        return False
    return math.hypot(b.xs[0] - a.xs[-1], b.ys[0] - a.ys[-1]) <= r * gap + tol


def select_tracklets(tls: list[Tracklet], width: float, fps: float, p: TrackParams = DEFAULT_PARAMS) -> list[Tracklet]:
    """Weighted interval scheduling with a penalty per implausible consecutive link."""
    if not tls:
        return []
    _, _, _, max_fill = params(width, fps)
    order = sorted(range(len(tls)), key=lambda i: tls[i].end)
    ends = [tls[i].end for i in order]
    best: list[float] = []
    prev: list[int] = []
    pm: list[tuple[float, int]] = []  # prefix max of best over end-sorted positions
    for pos, i in enumerate(order):
        t = tls[i]
        cv, cp = 0.0, -1
        far = bisect_left(ends, t.start - max_fill)  # all of these link implausibly (gap > MAX_FILL)
        if far > 0:
            v, q = pm[far - 1]
            if v - JUMP_PENALTY > cv:
                cv, cp = v - JUMP_PENALTY, q
        for q in range(far, bisect_left(ends, t.start)):
            v = best[q] - (0.0 if link_plausible(tls[order[q]], t, width, fps) else JUMP_PENALTY)
            if v > cv:
                cv, cp = v, q
        best.append(t.score(p.score_offset) + cv)
        prev.append(cp)
        pm.append((best[pos], pos) if not pm or best[pos] > pm[-1][0] else pm[-1])
    pos = max(range(len(order)), key=lambda p: best[p])
    chain = []
    while pos != -1:
        chain.append(tls[order[pos]])
        pos = prev[pos]
    return chain[::-1]


def _lerp(f: int, f0: int, p0: tuple[float, float], f1: int, p1: tuple[float, float]) -> tuple[float, float]:
    a = (f - f0) / (f1 - f0)
    return p0[0] + a * (p1[0] - p0[0]), p0[1] + a * (p1[1] - p0[1])


def strongest(fd: list[Det], conf: float) -> Det | None:
    c = [d for d in fd if d[2] >= conf]
    return max(c, key=lambda d: d[2]) if c else None


def _logit(c: float) -> float:
    c = min(max(c, 1e-4), 1 - 1e-4)
    return math.log(c / (1 - c))


def static_flags(world: list[list[tuple[float, float]]], width: float, fps: float) -> list[list[bool]]:
    """Per detection: True if, in >= V_STATIC_FRAC of the other frames within +-V_STATIC_H_S, some detection
    lies within V_STATIC_R % width of it (world coordinates). A grid hash keeps this linear in detections."""
    n = len(world)
    h = max(1, int(V_STATIC_H_S * fps + 0.5))
    r = V_STATIC_R * width / 100
    grid: dict[tuple[int, int], list[tuple[int, float, float]]] = {}
    for f, row in enumerate(world):
        for x, y in row:
            grid.setdefault((int(x // r), int(y // r)), []).append((f, x, y))
    flags = []
    for f, row in enumerate(world):
        lo, hi = max(0, f - h), min(n - 1, f + h)
        tot = hi - lo  # other frames in the window
        out = []
        for x, y in row:
            cx, cy = int(x // r), int(y // r)
            near: set[int] = set()
            for gx in (cx - 1, cx, cx + 1):
                for gy in (cy - 1, cy, cy + 1):
                    for g, a, b in grid.get((gx, gy), ()):
                        if g != f and lo <= g <= hi and (a - x) ** 2 + (b - y) ** 2 <= r * r:
                            near.add(g)
            out.append(tot > 0 and len(near) / tot >= V_STATIC_FRAC)
        flags.append(out)
    return flags


def track_viterbi(dets: list[list[Det]], width: float, fps: float,
                  cam: list[tuple[float, float]] | None, p: TrackParams) -> list[Out]:
    """Frame-level max-score path: per frame the puck is one candidate detection or absent.

    Score = sum of emissions (logit(conf) - logit(v_theta) - v_static*[static]) minus v_entry per track start,
    minus a Gaussian prediction-error cost per link and V_MISS per skipped frame. A link joins detections
    g <= G = int(V_GAP_S*fps + 0.5) frames apart in world coordinates (camera shift removed) and must be slower than
    V_VMAX; if it is within V_GATE sigmas of the constant-velocity prediction it costs the Gaussian term, otherwise
    it is a "maneuver" link (shot, deflection) costing V_MANEUVER and the velocity resets to the link velocity.
    Approximate: the velocity used to predict a link rides on the best path into each state rather than being
    part of the state, so the optimum is not guaranteed. Output: path detections "detected" (exact input x, y); gaps of 2..int(v_fill_s*fps + 0.5)
    frames in a link are linearly "filled" in world coordinates; longer links and absent frames are "lost".
    """
    n = len(dets)
    u, k = width / 100, 30 / fps
    gmax = max(1, int(V_GAP_S * fps + 0.5))
    cap = max(1, int(p.v_fill_s * fps + 0.5))
    cand = [sorted((d for d in fd if d[2] >= p.det_conf), key=lambda d: -d[2])[:V_TOPK] for fd in dets]
    cum: list[tuple[float, float]] = []
    cx = cy = 0.0
    for dx, dy in cam if cam is not None else [(0.0, 0.0)] * n:
        cx, cy = cx + dx, cy + dy
        cum.append((cx, cy))
    world = [[(d[0] - cum[f][0], d[1] - cum[f][1]) for d in cand[f]] for f in range(n)]
    flags = static_flags(world, width, fps) if cam is not None and p.v_static > 0 else None
    base = _logit(p.v_theta)
    score: list[list[float]] = []
    back: list[list[tuple[int, int] | None]] = []  # (frame, index) of the previous detection; None = entry
    vel: list[list[tuple[float, float] | None]] = []
    best = [0.0] * n  # B[f]
    best_ref: list[tuple[int, int] | None] = [None] * n  # best state at f: (f, j) or None = no puck
    nopuck_prev: list[tuple[int, int] | None] = [None] * n  # no-puck at f points back to best_ref[f-1]
    vmax, sig0 = V_VMAX * u * k, p.v_sigma * u
    escale = k if p.v_fps_scale else 1.0
    for f in range(n):
        prev_b = best[f - 1] if f else 0.0
        prev_ref = best_ref[f - 1] if f else None
        nopuck_prev[f] = prev_ref
        sf, bf, vf = [], [], []
        for j, (x, y, c) in enumerate(cand[f]):
            wx, wy = world[f][j]
            top, ptr, v_new = prev_b - p.v_entry, None, None
            for g in range(1, min(gmax, f) + 1):
                q = f - g
                for i, (px, py) in enumerate(world[q]):
                    vx, vy = (wx - px) / g, (wy - py) / g
                    if math.hypot(vx, vy) > vmax:
                        continue
                    pv = vel[q][i]
                    reset = pv is None
                    if reset:
                        cost = 0.0
                    else:
                        r = math.hypot(wx - (px + pv[0] * g), wy - (py + pv[1] * g))
                        s = sig0 * max(1.0, g * k)
                        if r > V_GATE * s:
                            cost, reset = V_MANEUVER, True
                        else:
                            cost = r * r / (2 * s * s)
                    val = score[q][i] - cost - V_MISS * k * (g - 1)
                    if val > top:
                        top, ptr = val, (q, i)
                        v_new = (vx, vy) if reset else (V_ALPHA * pv[0] + (1 - V_ALPHA) * vx,
                                                              V_ALPHA * pv[1] + (1 - V_ALPHA) * vy)
            e = (_logit(c) - base - (p.v_static if flags is not None and flags[f][j] else 0.0)) * escale
            sf.append(top + e)
            bf.append(ptr)
            vf.append(v_new)
        score.append(sf)
        back.append(bf)
        vel.append(vf)
        best[f], best_ref[f] = prev_b, None  # no-puck wins ties
        for j, s in enumerate(sf):
            if s > best[f]:
                best[f], best_ref[f] = s, (f, j)
    out: list[Out] = [(None, None, "lost")] * n
    ref = best_ref[n - 1] if n else None
    f = n - 1
    while f >= 0:
        if ref is None:  # no puck at f
            ref = nopuck_prev[f]
            f -= 1
            continue
        f, j = ref
        x, y, _ = cand[f][j]
        out[f] = (x, y, "detected")
        link = back[f][j]
        if link is None:  # entry: continue from the best state at f-1
            ref = best_ref[f - 1] if f else None
            f -= 1
            continue
        q, i = link
        g = f - q
        if 1 < g <= cap:
            (x0, y0), (x1, y1) = world[q][i], world[f][j]
            for h in range(q + 1, f):
                a = (h - q) / g
                out[h] = (x0 + a * (x1 - x0) + cum[h][0], y0 + a * (y1 - y0) + cum[h][1], "filled")
        ref, f = (q, i), q
    return out


def track(dets: list[list[Det]], width: float, fps: float,
          cam: list[tuple[float, float]] | None = None, p: TrackParams = DEFAULT_PARAMS) -> list[Out]:
    """Tracked puck per frame: detected, filled (interpolated) or lost.

    cam: per-frame (dx, dy) camera shift aligned with dets; None disables the static-object penalty.
    algo "viterbi" is handled by track_viterbi. The "chain" algorithm works in these steps:
      1. keep detections with conf >= det_conf and link them per frame into tracklets with an optimal
         (Hungarian) gated assignment
      2. drop tracklets with mean conf < min_mean_conf (0 disables)
      3. score a tracklet as sum(conf - score_offset), so many weak detections do not beat a few strong ones
      4. with cam, a tracklet whose world speed (path length minus the camera shift) is below static_speed
         (% width/s) is a static object (logo, marking, net post); its score is multiplied by static_weight
      5. pick the non-overlapping chain that maximizes score minus JUMP_PENALTY per implausible link
      6. fill a gap inside a tracklet or between plausibly linked tracklets by interpolation when the
         bounding detections are <= round(max_fill_s*fps) frames apart; a filled frame with a detection of
         conf >= override_conf near the interpolated point (within the association gate) outputs that
         detection ("detected") instead
      7. optionally, a frame still lost whose best detection has conf >= fallback_conf outputs it
    """
    if p.algo == "viterbi":
        return track_viterbi(dets, width, fps, cam, p)
    if p.algo != "chain":
        raise SystemExit(f"unknown algo {p.algo!r}; expected one of {list(ALGOS)}")
    dets = [[d for d in fd if d[2] >= p.det_conf] for fd in dets]
    out: list[Out] = [(None, None, "lost")] * len(dets)
    tls = build_tracklets(dets, width, fps)
    if cam is not None:
        apply_static_penalty(tls, cam, width, fps, p)
    chain = select_tracklets([t for t in tls if t.mean_conf >= p.min_mean_conf], width, fps, p)
    cap = max(1, round(p.max_fill_s * fps))
    r, tol, _, _ = params(width, fps)

    def fill(a: int, pa: tuple[float, float], b: int, pb: tuple[float, float]) -> None:
        if b - a > cap:
            return
        for g in range(a + 1, b):
            x, y = _lerp(g, a, pa, b, pb)
            s = strongest(dets[g], p.override_conf)
            near = s is not None and math.hypot(s[0] - x, s[1] - y) <= r * min(g - a, b - g) + tol
            out[g] = (s[0], s[1], "detected") if near else (x, y, "filled")

    for ti, t in enumerate(chain):
        for k, f in enumerate(t.fs):
            out[f] = (t.xs[k], t.ys[k], "detected")
        for k in range(len(t.fs) - 1):
            fill(t.fs[k], (t.xs[k], t.ys[k]), t.fs[k + 1], (t.xs[k + 1], t.ys[k + 1]))
        if ti + 1 < len(chain) and link_plausible(t, chain[ti + 1], width, fps):
            n = chain[ti + 1]
            fill(t.end, (t.xs[-1], t.ys[-1]), n.start, (n.xs[0], n.ys[0]))
    if p.fallback_conf is not None:
        for f, o in enumerate(out):
            s = strongest(dets[f], p.fallback_conf) if o[2] == "lost" else None
            if s:
                out[f] = (s[0], s[1], "detected")
    return out


# ---------------------------------------------------------------- eval

def is_hit(out: Out, label_xy: tuple[float, float], width: float) -> bool:
    if out[0] is None:
        return False
    return math.hypot(out[0] - label_xy[0], out[1] - label_xy[1]) <= max(10.0, 0.006 * width)


def puck_dets(frames: dict, f0: int, f1: int, puck_cls: int) -> list[list[Det]]:
    """Per-frame (cx, cy, conf) puck detections for clip frames [f0, f1)."""
    out = []
    for f in range(f0, f1):
        out.append([((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[4]) for b in frames.get(str(f), []) if int(b[5]) == puck_cls])
    return out


def puck_class(data: dict) -> int:
    names = data.get("names") or {}
    return next((int(k) for k, v in names.items() if v == "puck"), 5)


def cam_list(data: dict, f0: int, f1: int, name: str, warn: bool = True) -> list[tuple[float, float]] | None:
    """Per-frame (dx, dy) for clip frames [f0, f1) from the cache, or None (with a warning) if absent."""
    cam = data.get("cam")
    if not cam:
        if warn:
            print(f"{name}: no 'cam' in cache, static penalty off (run puck_detect.py --cam-only)")
        return None
    return [(cam[str(f)][0], cam[str(f)][1]) if str(f) in cam else (0.0, 0.0) for f in range(f0, f1)]


def parse_params(text: str | None) -> TrackParams:
    """TrackParams from a JSON object of overrides, e.g. '{"score_offset":0.15}'."""
    if not text:
        return DEFAULT_PARAMS
    over = json.loads(text)
    bad = set(over) - set(asdict(DEFAULT_PARAMS))
    if bad:
        raise SystemExit(f"unknown TrackParams field(s): {sorted(bad)}")
    p = replace(DEFAULT_PARAMS, **over)
    if p.algo not in ALGOS:
        raise SystemExit(f"unknown algo {p.algo!r}; expected one of {list(ALGOS)}")
    return p


# ---------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval (lo, hi) for k successes out of n, as fractions."""
    if n == 0:
        return 0.0, 1.0
    ph = k / n
    d = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / d
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p: binomial(b + c, 0.5) on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


# ---------------------------------------------------------------- eval

THRESH = (5, 10, 20, 40)


@dataclass
class Item:
    """One labeled window: detections plus the label at clip frame offset i."""
    vid: str
    name: str
    fmt: str
    orig30: bool
    visible: bool
    label_xy: tuple[float, float] | None
    width: float
    fps: float
    i: int
    dets: list[list[Det]]
    cam: list[tuple[float, float]] | None


def load_items(vid: str, data: dict, fmt: str) -> list[Item]:
    """Labeled windows of one cache (parsed once; tune reuses them for every grid point)."""
    from feas_common import pick_frames, read_puck_labels

    labels = read_puck_labels(vid)
    orig = {p.name for p in pick_frames(vid)}
    width, fps, pc = data["width"], data["fps"], puck_class(data)
    has_cam = bool(data.get("cam"))
    if not has_cam:
        cam_list(data, 0, 0, vid)  # warn once per game
    items = []
    for w in data["windows"]:
        lab = labels.get(w["label_frame"] or "")
        c = w["label_clip_frame"]
        if lab is None or c is None or (lab.puck_visible and not lab.puck_xy):
            continue
        items.append(Item(vid, w["label_frame"], fmt, w["label_frame"] in orig, bool(lab.puck_visible),
                          tuple(lab.puck_xy) if lab.puck_visible else None, width, fps, c - w["start"],
                          puck_dets(data["frames"], w["start"], w["end"], pc),
                          cam_list(data, w["start"], w["end"], vid, warn=False) if has_cam else None))
    return items


def _record(it: Item, raw: Out, trk: Out) -> dict:
    def px(o: Out) -> float | None:
        return None if o[0] is None or it.label_xy is None else math.hypot(o[0] - it.label_xy[0], o[1] - it.label_xy[1])

    return {"vid": it.vid, "frame": it.name, "format": it.fmt, "orig30": it.orig30, "visible": it.visible,
            "raw_out": raw[0] is not None, "trk_out": trk[0] is not None, "raw_px": px(raw), "trk_px": px(trk),
            "raw_hit": it.visible and is_hit(raw, it.label_xy, it.width),
            "trk_hit": it.visible and is_hit(trk, it.label_xy, it.width)}


def run_items(items: list[Item], p: TrackParams) -> list[dict]:
    """Per-frame records (raw best detection and tracker output vs the label) for the windows."""
    return [_record(it, raw_best(it.dets)[it.i], track(it.dets, it.width, it.fps, it.cam, p)[it.i]) for it in items]


def stats(recs: list[dict]) -> dict:
    vis = [r for r in recs if r["visible"]]
    neg = [r for r in recs if not r["visible"]]
    return {"n": len(vis), "wrong": sum(r["trk_out"] and not r["trk_hit"] for r in vis), "raw_hit": sum(r["raw_hit"] for r in vis), "trk_hit": sum(r["trk_hit"] for r in vis),
            **{f"trk_{t}px": sum(r["trk_px"] is not None and r["trk_px"] <= t for r in vis) for t in THRESH},
            "neg": len(neg), "raw_false": sum(r["raw_out"] for r in neg), "trk_false": sum(r["trk_out"] for r in neg)}


def summarize(recs: list[dict]) -> dict:
    """stats per game, per format and TOTAL (keys: vid, 'fmt:<format>', 'TOTAL')."""
    out = {}
    for v in sorted({r["vid"] for r in recs}):
        out[v] = stats([r for r in recs if r["vid"] == v])
    for f in sorted({r["format"] for r in recs}):
        out[f"fmt:{f}"] = stats([r for r in recs if r["format"] == f])
    out["TOTAL"] = stats(recs)
    return out


def print_table(summary: dict) -> None:
    print(f"{'':14}{'n':>4}{'raw':>5}{'trk':>5}{'trk%':>6}{'95% CI':>11}{'wrong':>6}{'<=5':>5}{'<=10':>5}{'<=20':>5}{'<=40':>5}{'neg':>5}{'false':>6}")
    for k, c in summary.items():
        lo, hi = wilson(c["trk_hit"], c["n"])
        pct = 100 * c["trk_hit"] / c["n"] if c["n"] else 0
        print(f"{k:14}{c['n']:4}{c['raw_hit']:5}{c['trk_hit']:5}{pct:6.0f}{f'{100 * lo:.0f}-{100 * hi:.0f}':>11}{c['wrong']:6}"
              f"{c['trk_5px']:5}{c['trk_10px']:5}{c['trk_20px']:5}{c['trk_40px']:5}{c['neg']:5}{c['trk_false']:6}")


def parse_folds(folds: list[str]) -> list[tuple[str, str]]:
    """['extB=v1,v3', 'extA=v2'] -> [(vid, tag), ...]."""
    out = []
    for f in folds:
        tag, _, ids = f.partition("=")
        if not tag or not ids:
            raise SystemExit(f"--fold expects TAG=id,id,...; got {f!r}")
        out += [(v, tag) for v in ids.split(",") if v]
    return out


def game_sources(ids: list[str], tag: str, folds: list[str]) -> list[tuple[str, str]]:
    if folds:
        return parse_folds(folds)
    suffix = f"_{tag}" if tag else ""
    ids = ids or sorted(p.name.split("_dets_")[0] for p in OUT_DIR.glob(f"*_dets_labeled{suffix}.json"))
    return [(v, tag) for v in ids]


def common_half_window(halves: dict[str, float]) -> float:
    """The one half window (s) shared by all games; SystemExit if they differ."""
    if len(set(halves.values())) > 1:
        raise SystemExit(f"games use different --half-window values {halves}; rebuild the caches with one value")
    return next(iter(halves.values()), 1.0)


def load_games(sources: list[tuple[str, str]]) -> tuple[dict[str, list[Item]], float]:
    """(items per game, common half window in s)."""
    from puck_detect import dets_path, half_window_of

    fmts = {r["id"]: r["format"] for r in load_sources()}
    games, halves = {}, {}
    for vid, tag in sources:
        p = dets_path(vid, tag=tag)
        if not p.exists():
            print(f"{vid}: no {p.name}, skipped")
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        halves[vid] = half_window_of(data)
        games[vid] = load_items(vid, data, fmts.get(vid, "?"))
    return games, common_half_window(halves)


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--ids", dest="ids_opt", nargs="+", default=[], help="same as the positional ids")
    ap.add_argument("--tag", default="", help="read <id>_dets_labeled_<tag>.json (fine-tuned model)")
    ap.add_argument("--fold", action="append", default=[], metavar="TAG=ids",
                    help="repeatable, e.g. --fold extB=v1,v3,v5 --fold extA=v2,v4 (model that did not train on those games)")
    ap.add_argument("--name", default="", help="output file name suffix (default: the --tag)")


def out_name(kind: str, a) -> Path:
    name = a.name or a.tag
    return OUT_DIR / f"puck_track_{kind}{'_' + name if name else ''}.json"


def cmd_eval(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="puck_track.py eval")
    add_common_args(ap)
    ap.add_argument("--params", help='JSON overrides of TrackParams, e.g. \'{"score_offset":0.15}\'')
    a = ap.parse_args(argv)
    p = parse_params(a.params)
    games, half = load_games(game_sources(a.ids + a.ids_opt, a.tag, a.fold))
    recs = [r for items in games.values() for r in run_items(items, p)]
    summary = summarize(recs)
    print_table(summary)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_name("eval", a).write_text(json.dumps({"params": asdict(p), "half_window_s": half, "summary": summary, "records": recs}, indent=1),
                                   encoding="utf-8")
    return 0


def load_eval(path: str) -> tuple[dict[tuple[str, str], dict], float]:
    """(records keyed by (vid, frame), half window in s; missing key = 1.0)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "records" not in data:
        raise SystemExit(f"{path}: no per-frame records (rerun eval with this version)")
    return {(r["vid"], r["frame"]): r for r in data["records"]}, float(data.get("half_window_s", 1.0))


def paired(a: dict, b: dict, visible: bool, key: str) -> tuple[int, int, int, float]:
    """(frames, A-only, B-only, McNemar p) over frames present in both with the given visibility."""
    ks = [k for k in a if k in b and a[k]["visible"] == visible]
    x = sum(bool(a[k][key]) and not b[k][key] for k in ks)
    y = sum(bool(b[k][key]) and not a[k][key] for k in ks)
    return len(ks), x, y, mcnemar_p(x, y)


def cmd_compare(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="puck_track.py compare")
    ap.add_argument("a")
    ap.add_argument("b")
    a = ap.parse_args(argv)
    (ra, ha), (rb, hb) = load_eval(a.a), load_eval(a.b)
    if ha != hb:
        raise SystemExit(f"half windows differ ({ha:g} s vs {hb:g} s); compare evals built on the same windows")
    n, x, y, pv = paired(ra, rb, True, "trk_hit")
    print(f"visible frames (paired n={n}): hit A only b={x}, hit B only c={y}, McNemar p={pv:.3f}")
    n, x, y, pv = paired(ra, rb, False, "trk_out")
    print(f"negative frames (paired n={n}): false puck A only b={x}, B only c={y}, McNemar p={pv:.3f}")
    return 0


# ---------------------------------------------------------------- tune

GRID = {"score_offset": (0.05, 0.1, 0.15, 0.2, 0.25, 0.3), "min_mean_conf": (0.0, 0.15, 0.3),
        "max_fill_s": (0.1, 0.3), "fallback_conf": (None, 0.5)}
GRID_VITERBI = {"v_theta": (0.25, 0.3), "v_entry": (6.0, 8.0, 11.0)}  # v_sigma, v_fill_s fixed at defaults
GRID_VITERBI_WIDE = {"v_theta": (0.2, 0.25, 0.3, 0.35), "v_entry": (4.0, 6.0, 8.0, 11.0, 15.0), "v_sigma": (0.6, 1.0, 1.5)}
FALSE_WEIGHT = 1.0  # a false puck = output on a negative frame or at the wrong place on a visible frame


def tune_grid(algo: str = "chain", wide: bool = False) -> dict[str, tuple]:
    if algo == "viterbi":
        return GRID_VITERBI_WIDE if wide else GRID_VITERBI
    return GRID


def grid_params(algo: str = "chain", wide: bool = False) -> list[TrackParams]:
    grid = tune_grid(algo, wide)
    base = replace(DEFAULT_PARAMS, algo=algo)
    return [replace(base, **dict(zip(grid, vals))) for vals in itertools.product(*grid.values())]


def objective(hits: int, false: int) -> float:
    return hits - FALSE_WEIGHT * false


def pick(table: dict[str, list[tuple[int, int]]], games: list[str]) -> int:
    """Grid index maximizing hits - FALSE_WEIGHT * false summed over games; ties -> fewer false, then earlier index."""
    def key(k: int) -> tuple[float, int, int]:
        h = sum(table[g][k][0] for g in games)
        f = sum(table[g][k][1] for g in games)
        return objective(h, f), -f, -k
    return max(range(len(table[games[0]])), key=key)


def logo(table: dict[str, list[tuple[int, int]]]) -> dict[str, int]:
    """Leave-one-game-out: grid index chosen on the other games, per held-out game."""
    return {g: pick(table, [o for o in table if o != g]) for g in table} if len(table) > 1 else {}


def cmd_tune(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="puck_track.py tune")
    add_common_args(ap)
    ap.add_argument("--algo", choices=ALGOS, default="viterbi")
    ap.add_argument("--wide", action="store_true", help="larger grid (viterbi only)")
    a = ap.parse_args(argv)
    if a.wide and a.algo != "viterbi":
        raise SystemExit("--wide is only defined for --algo viterbi")
    games, half = load_games(game_sources(a.ids + a.ids_opt, a.tag, a.fold))
    if len(games) < 2:
        raise SystemExit("tune needs at least 2 games")
    grid = grid_params(a.algo, a.wide)
    base = replace(DEFAULT_PARAMS, algo=a.algo)
    names = tune_grid(a.algo, a.wide)
    counts = {g: (sum(it.visible for it in items), sum(not it.visible for it in items)) for g, items in games.items()}
    table: dict[str, list[tuple[int, int]]] = {}
    for g, items in games.items():
        table[g] = []
        for p in grid:
            st = stats(run_items(items, p))
            table[g].append((st["trk_hit"], st["trk_false"] + st["wrong"]))
    default = {g: run_default(items, base) for g, items in games.items()}

    def brief(p: TrackParams) -> str:
        return " ".join(f"{k}={getattr(p, k)}" for k in names)

    chosen = logo(table)
    cv_h = cv_f = 0
    print("leave-one-game-out (params chosen on the other games; held-out hits/n, false = negatives + wrong outputs):")
    for g, k in chosen.items():
        h, f = table[g][k]
        cv_h, cv_f = cv_h + h, cv_f + f
        print(f"  {g}: {brief(grid[k])}  hits {h}/{counts[g][0]}  false {f}/{counts[g][0] + counts[g][1]}")
    n, neg = sum(c[0] for c in counts.values()), sum(c[0] + c[1] for c in counts.values())  # neg = frames a false puck can occur on
    print(f"CV total: hits {cv_h}/{n}  false {cv_f}/{neg}  objective {objective(cv_h, cv_f):.1f}")
    allk = pick(table, list(table))
    ah, af = (sum(table[g][allk][i] for g in table) for i in (0, 1))
    print(f"all-games params: {brief(grid[allk])}  hits {ah}/{n}  false {af}/{neg}  objective {objective(ah, af):.1f}")
    dh, df = (sum(d[i] for d in default.values()) for i in (0, 1))
    print(f"default params:   {brief(base)}  hits {dh}/{n}  false {df}/{neg}  objective {objective(dh, df):.1f}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = {"algo": a.algo, "wide": a.wide, "grid_spec": {k: list(v) for k, v in names.items()}, "half_window_s": half, "grid": [asdict(p) for p in grid], "table": table, "counts": counts,
           "logo": {g: {"params": asdict(grid[k]), "hits": table[g][k][0], "false": table[g][k][1]} for g, k in chosen.items()},
           "cv_total": {"hits": cv_h, "false": cv_f, "n": n, "neg": neg},
           "all_games": {"params": asdict(grid[allk]), "hits": ah, "false": af},
           "default": {"params": asdict(base), "hits": dh, "false": df}}
    out_name("tune", a).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


def run_default(items: list[Item], p: TrackParams = DEFAULT_PARAMS) -> tuple[int, int]:
    st = stats(run_items(items, p))
    return st["trk_hit"], st["trk_false"] + st["wrong"]


# ---------------------------------------------------------------- render

def _ffmpeg_pipe(tmp, ow: int, fps: float, crf: int):
    return subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ow}x{OUT_H}",
         "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)],
        stdin=subprocess.PIPE,
    )


def _shrink(src, dst, fps: float, crf: int, halve: bool) -> bool:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src)]
    if halve:
        cmd += ["-vf", f"fps={fps / 2:.3f}"]
    cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(dst)]
    return subprocess.run(cmd).returncode == 0


def cmd_render(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="puck_track.py render")
    ap.add_argument("id")
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--seconds", type=int, required=True)
    ap.add_argument("--tag", default="", help="read <id>_dets_<S>_<N>_<tag>.json and write <id>_puck_track_<tag>.mp4")
    ap.add_argument("--params", help="JSON overrides of TrackParams")
    a = ap.parse_args(argv)

    import cv2

    from puck_detect import dets_path

    p = dets_path(a.id, a.start, a.seconds, a.tag)
    if not p.exists():
        print(f"missing {p.name}; run puck_detect.py first")
        return 1
    data = json.loads(p.read_text(encoding="utf-8"))
    fps, width, height = data["fps"], data["width"], data["height"]
    win = data["windows"][0]
    f0, f1 = win["start"], win["end"]
    pc = puck_class(data)
    goalie = next((int(k) for k, v in (data.get("names") or {}).items() if v == "goalie"), 3)
    dets = puck_dets(data["frames"], f0, f1, pc)
    tr = track(dets, width, fps, cam_list(data, f0, f1, a.id), parse_params(a.params))

    s = OUT_H / height
    ow = round(width * s) // 2 * 2
    cap = cv2.VideoCapture(str(clip_path(a.id)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{a.id}_puck_track{'_' + a.tag if a.tag else ''}.mp4"
    tmp = out_path.with_suffix(".tmp.mp4")
    ff = _ffmpeg_pipe(tmp, ow, fps, 28)
    RED, YELLOW, ORANGE, GREEN, WHITE, BLACK = (40, 40, 255), (0, 230, 255), (0, 140, 255), (60, 220, 60), (255, 255, 255), (0, 0, 0)

    def text(img, t, org, scale=0.8, color=WHITE):
        cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, 5, cv2.LINE_AA)
        cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)

    n_done = 0
    for i in range(f1 - f0):
        ok, frame = cap.read()
        if not ok:
            break
        o = cv2.resize(frame, (ow, OUT_H), interpolation=cv2.INTER_AREA)
        for b in data["frames"].get(str(f0 + i), []):
            x1, y1, x2, y2 = (int(v * s) for v in b[:4])
            if int(b[5]) == pc and b[4] >= RAW_CONF:
                cv2.circle(o, ((x1 + x2) // 2, (y1 + y2) // 2), 3, RED, -1)
            elif int(b[5]) == goalie and b[4] >= RAW_CONF:
                cv2.rectangle(o, (x1, y1), (x2, y2), GREEN, 2)
        pts = [(round(tr[j][0] * s), round(tr[j][1] * s)) for j in range(max(0, i - round(fps)), i + 1) if tr[j][0] is not None]
        for q0, q1 in zip(pts, pts[1:]):
            cv2.line(o, q0, q1, YELLOW, 2)
        x, y, st = tr[i]
        if x is not None:
            c = (round(x * s), round(y * s))
            if st == "detected":
                cv2.circle(o, c, 12, YELLOW, 2)
            else:
                for ang in range(0, 360, 60):
                    cv2.ellipse(o, c, (12, 12), 0, ang, ang + 30, ORANGE, 2)
        text(o, f"{a.id}  sample +{(f0 + i) / fps:6.1f}s   tracked ({st})", (15, 35))
        text(o, "red = raw puck  yellow ring = tracked  orange dashed = filled  green = goalie", (15, OUT_H - 18), 0.6)
        ff.stdin.write(o.tobytes())
        n_done += 1
    cap.release()
    ff.stdin.close()
    if ff.wait() != 0:
        print("ffmpeg failed")
        return 1
    final = tmp
    if tmp.stat().st_size > MAX_MB * 1e6:
        small = out_path.with_suffix(".small.mp4")
        for halve in (False, True):
            if _shrink(tmp, small, fps, 30, halve) and small.stat().st_size <= MAX_MB * 1e6:
                break
        tmp.unlink()
        final = small
    final.replace(out_path)
    cnt = {k: sum(1 for t in tr[:n_done] if t[2] == k) for k in ("detected", "filled", "lost")}
    pct = {k: 100 * v / max(1, n_done) for k, v in cnt.items()}
    mb = out_path.stat().st_size / 1e6
    print(f"{out_path.relative_to(ROOT)}: {n_done} frames, {mb:.1f} MB, detected {pct['detected']:.0f}% "
          f"filled {pct['filled']:.0f}% lost {pct['lost']:.0f}%")
    return 0


def main(argv: list[str]) -> int:
    cmds = {"eval": cmd_eval, "compare": cmd_compare, "tune": cmd_tune, "render": cmd_render}
    if not argv or argv[0] not in cmds:
        print(__doc__)
        return 2
    return cmds[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
