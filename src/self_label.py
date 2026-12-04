"""Pseudo-label pucks on full games of the training folds to build extra training images.

Runs on the GPU PC (python 3.10, ultralytics, CUDA) on full games in <repo>/footage/raw/<id>.mp4. Every
--every seconds it detects all frames of a --burst second window (conf 0.05, imgsz 1280), estimates camera
shifts like puck_detect, and runs puck_track.track() with the chain tracker. The burst centre frame (or the
nearest usable one within +-0.2 s) is accepted when it is "detected" with conf >= --min-conf, lies in a
tracklet lasting >= --min-dur s whose world speed is >= --min-speed % of width/s, and no other puck
detection >= 0.3 is more than 3% of the width away. A whole burst is rejected ("multi_puck", e.g. warm-ups)
if two non-static tracklets (mean conf >= 0.2) coexist more than 5% of the width apart.

Folds are by game (FOLD_GAMES): fold A pseudo-labels only v1 v3 v5 with the fold-A model
(models/ext/puck_ft_A.pt), fold B only v2 v4 with the fold-B model. The weights file stem must end with
_<fold> (override with --allow-weights-mismatch); stats.json records fold, weights path and sha1, and
merge refuses a fold whose stats name another fold. Accepted frames are written as full-resolution JPEG
(q95) plus YOLO labels (puck = class 5, plus base-model pseudo boxes of the other classes at conf >= 0.5).
The sample window (sample_start..sample_end +-5 s) is skipped.

Output (--out, default ~/goalie_data/self_built): <fold>/<id>/images|labels, <fold>/<id>/stats.json and
self_<fold>_train.txt. Run build_ext_dataset.py --merge-into first, then `self_label.py merge`. Merge is
idempotent: it creates a missing *.orig (from the list without self lines) before appending, and only
removes absolute lines under --out. The output contains youth game frames, so delete it after training.

Usage:
  self_label.py build --fold A|B [--games v1 v3] [--weights W] [--device 0] [--every 10] [--burst 1.0]
                      [--min-conf 0.35] [--min-dur 0.3] [--min-speed 10] [--max-per-game 1500] [--out DIR]
                      [--allow-weights-mismatch]
  self_label.py merge --into ~/goalie_train [--out DIR]   add self_<fold>_train.txt to <bundle>/data/<fold>_train.txt
  self_label.py precision-check                           pseudo-label precision on held-out labeled caches (no footage)
  self_label.py clean [--out DIR]                         delete --out
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

from common import ROOT, load_sources, raw_path
from puck_track import (DEFAULT_PARAMS, Tracklet, apply_static_penalty, build_tracklets, is_hit, load_items,
                        puck_dets, track, wilson, world_speed)

PUCK = 5
FOLD_GAMES = {"A": ("v1", "v3", "v5"), "B": ("v2", "v4")}  # fold -> games it trains on (pseudo-labels come only from these)
TEST_GAMES = {"A": ("v2", "v4"), "B": ("v1", "v3", "v5")}  # held out per fold
EXT_TAG = "ext{fold}"  # labeled caches made by the fold model, e.g. v2_dets_labeled_extA.json
MIN_CONF = 0.35
MIN_DUR = 0.3  # s, minimum tracklet duration (end - start + 1) / fps
MIN_SPEED = 10.0  # % of width per second after camera compensation
MULTI_CONF = 0.2
MULTI_DIST = 0.05  # fraction of width
AMBIG_CONF = 0.3
AMBIG_DIST = 0.03  # fraction of width
CAND_WINDOW_S = 0.2
SAMPLE_MARGIN_S = 5.0
JPEG_QUALITY = 95
HOME = Path.home() / "goalie_data"

PD = tuple[float, float, float]  # (cx, cy, conf)


def check_fold_games(fold: str, games: list[str]) -> list[str]:
    """Games to label for a fold (default: all its training games); refuses any other game so held-out games are never labeled."""
    if fold not in FOLD_GAMES:
        raise SystemExit(f"fold must be one of {sorted(FOLD_GAMES)}, got {fold!r}")
    games = list(games) or list(FOLD_GAMES[fold])
    bad = [g for g in games if g not in FOLD_GAMES[fold]]
    if bad:
        raise SystemExit(f"fold {fold} trains on {', '.join(FOLD_GAMES[fold])}; refusing {', '.join(bad)} (test game: leak)")
    return games


def parse_hms(text: str) -> float:
    h, m, s = (float(x) for x in text.split(":"))
    return h * 3600 + m * 60 + s


def burst_times(duration: float, every: float, max_n: int, skip: tuple[float, float] | None = None,
                burst: float = 1.0) -> list[float]:
    """Burst centre times (s): every `every` s from every/2; bursts touching skip +-SAMPLE_MARGIN_S are dropped;
    more than max_n bursts are strided evenly so the whole game stays covered."""
    half = burst / 2
    times, t = [], every / 2
    while t + half <= duration:
        if skip is None or t + half < skip[0] - SAMPLE_MARGIN_S or t - half > skip[1] + SAMPLE_MARGIN_S:
            times.append(t)
        t += every
    if len(times) > max_n > 0:
        times = [times[int(i * len(times) / max_n)] for i in range(max_n)]
    return times


# ---------------------------------------------------------------- acceptance rule (pure)

def analyse(dets: list[list[PD]], width: float, fps: float, cam: list[tuple[float, float]] | None,
            min_speed: float = MIN_SPEED):
    """(tracker output, tracklets, static flags per tracklet) for one burst, default tracker params.
    A tracklet is static when its world speed (camera shift removed) is < min_speed % of width/s."""
    p = replace(DEFAULT_PARAMS, algo="chain")  # precision and acceptance are defined on chain tracklets
    out = track(dets, width, fps, cam, p)
    tls = build_tracklets([[d for d in fd if d[2] >= p.det_conf] for fd in dets], width, fps)
    cum, cx, cy = [], 0.0, 0.0
    for dx, dy in (cam if cam is not None else [(0.0, 0.0)] * len(dets)):
        cx, cy = cx + dx, cy + dy
        cum.append((cx, cy))
    static = [world_speed(t, cum, width, fps) < min_speed for t in tls]
    return out, tls, static


def multi_puck(tls: list[Tracklet], static: list[bool], width: float) -> bool:
    """True if two non-static tracklets (mean conf >= MULTI_CONF) share a frame more than MULTI_DIST of the width apart."""
    live = [t for t, s in zip(tls, static) if not s and t.mean_conf >= MULTI_CONF]
    for i, a in enumerate(live):
        pa = dict(zip(a.fs, zip(a.xs, a.ys)))
        for b in live[i + 1:]:
            for f, x, y in zip(b.fs, b.xs, b.ys):
                if f in pa and math.hypot(x - pa[f][0], y - pa[f][1]) > MULTI_DIST * width:
                    return True
    return False


def frame_verdict(f: int, dets: list[list[PD]], out, tls: list[Tracklet], static: list[bool], width: float,
                  fps: float, min_conf: float = MIN_CONF, min_dur: float = MIN_DUR) -> tuple[str | None, int | None]:
    """(None, index of the matching detection in dets[f]) if frame f is usable, else (reason, None)."""
    x, y, state = out[f]
    if state != "detected" or x is None:
        return "not_detected", None
    di = None
    for i, d in enumerate(dets[f]):
        if abs(d[0] - x) < 1e-6 and abs(d[1] - y) < 1e-6 and (di is None or d[2] > dets[f][di][2]):
            di = i
    if di is None:
        return "not_detected", None
    conf = dets[f][di][2]
    if conf < min_conf:
        return "low_conf", None
    hit = [k for k, t in enumerate(tls) if f in t.fs
           and abs(t.xs[t.fs.index(f)] - x) < 1e-6 and abs(t.ys[t.fs.index(f)] - y) < 1e-6]
    if not hit:
        return "no_tracklet", None
    k = max(hit, key=lambda k: len(tls[k].fs))
    if (tls[k].end - tls[k].start + 1) / fps < min_dur:
        return "short_tracklet", None
    if static[k]:
        return "static", None
    for i, d in enumerate(dets[f]):
        if i != di and d[2] >= AMBIG_CONF and math.hypot(d[0] - x, d[1] - y) > AMBIG_DIST * width:
            return "ambiguous", None
    return None, di


def candidate_order(centre: int, lo: int, hi: int, fps: float) -> list[int]:
    """Frames in [lo, hi) by distance from the centre, up to +-CAND_WINDOW_S."""
    r = round(CAND_WINDOW_S * fps)
    order = [centre]
    for d in range(1, r + 1):
        order += [centre - d, centre + d]
    return [f for f in order if lo <= f < hi]


def pick_frame(dets: list[list[PD]], width: float, fps: float, cam: list[tuple[float, float]] | None, centre: int,
               min_conf: float = MIN_CONF, min_dur: float = MIN_DUR,
               min_speed: float = MIN_SPEED) -> tuple[int | None, int | None, str]:
    """(frame index, matching detection index, reason): the centre frame or the nearest usable one.
    The reason is "ok" when accepted, "multi_puck" for a rejected burst, else the centre frame's reject reason."""
    out, tls, static = analyse(dets, width, fps, cam, min_speed)
    if multi_puck(tls, static, width):
        return None, None, "multi_puck"
    first = None
    for f in candidate_order(centre, 0, len(dets), fps):
        why, di = frame_verdict(f, dets, out, tls, static, width, fps, min_conf, min_dur)
        if first is None:
            first = why
        if why is None:
            return f, di, "ok"
    return None, None, first or "not_detected"


# ---------------------------------------------------------------- labels and lists (pure)

def puck_label_line(box: list[float], W: int, H: int) -> str:
    x1, y1, x2, y2 = box[:4]
    return f"{PUCK} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


def list_images(out: Path, fold: str) -> list[str]:
    """Absolute paths of every built image of a fold that has a label file."""
    paths = []
    for img in sorted((out / fold).glob("*/images/*.jpg")):
        if (img.parent.parent / "labels" / (img.stem + ".txt")).exists():
            paths.append(str(img))
    return paths


def merge_into(bundle: Path, out: Path) -> dict[str, int]:
    """Replace this out dir's lines in <bundle>/data/<fold>_train.txt with self_<fold>_train.txt; returns lines added.
    Idempotent. A missing <fold>_train.txt.orig is created first from the list without self lines (so a later
    ext merge never captures self lines); existing *.orig files are never touched. Refuses a fold whose
    stats.json files name another fold."""
    out = out.expanduser().resolve()
    added = {}
    for fold in sorted(FOLD_GAMES):
        src = out / f"self_{fold}_train.txt"
        if not src.exists():
            continue
        for sj in sorted((out / fold).glob("*/stats.json")):
            got = json.loads(sj.read_text()).get("fold")
            if got != fold:
                raise SystemExit(f"{sj} says fold {got!r}, not {fold}: refusing to merge (leak)")
        f = bundle / "data" / f"{fold}_train.txt"
        mine = src.read_text().splitlines()
        keep = [l for l in f.read_text().splitlines() if not _under(l, out)]
        orig = f.with_name(f.name + ".orig")
        if not orig.exists():
            orig.write_text("".join(l + "\n" for l in keep))
        f.write_text("".join(l + "\n" for l in keep + mine))
        added[fold] = len(mine)
    return added


def _under(line: str, root: Path) -> bool:
    """True for an absolute path under root; relative lines are never self lines."""
    if not Path(line).is_absolute():
        return False
    try:
        Path(line).resolve().relative_to(root)
        return True
    except ValueError:
        return False


def weights_match_fold(weights: Path, fold: str) -> bool:
    return Path(weights).stem.endswith(f"_{fold}")


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- build (GPU PC)

def build_game(vid: str, fold: str, det, base, a, out: Path) -> dict:
    import cv2
    from build_ext_dataset import result_lines
    from puck_detect import cam_gray, cam_shift

    src = next(r for r in load_sources([vid]))
    window = (parse_hms(src["sample_start"]), parse_hms(src["sample_end"]))
    cap = cv2.VideoCapture(str(raw_path(vid)))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {raw_path(vid)}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    gdir = out / fold / vid
    shutil.rmtree(gdir, ignore_errors=True)
    (gdir / "images").mkdir(parents=True)
    (gdir / "labels").mkdir()
    times = burst_times(n_frames / fps, a.every, a.max_per_game, window, a.burst)
    nb = max(1, round(a.burst * fps))
    st = {"id": vid, "fold": fold, "weights": str(a.weights), "weights_sha1": sha1_file(a.weights), "bursts": 0, "accepted": 0, "rejected": {},
          "decode_failed": 0, "mean_conf": None, "planned_bursts": len(times)}
    confs: list[float] = []
    for t in times:
        if st["accepted"] >= a.max_per_game:
            break
        st["bursts"] += 1
        c = round(t * fps)
        f0 = max(0, c - nb // 2)
        f1 = min(n_frames, f0 + nb)
        frames: dict[str, list] = {}
        cam: dict[str, list] = {}
        imgs = []  # BGR frames of the burst: the saved image is exactly the frame that was detected
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        prev = None
        for f in range(f0, f1):
            ok, frame = cap.read()
            if not ok:
                break
            imgs.append(frame)
            frames[str(f)] = det(frame)
            cur = cam_gray(frame)
            cam[str(f)] = [0, 0, 1] if prev is None else cam_shift(prev, cur, W)
            prev = cur
        if len(frames) < f1 - f0:
            st["decode_failed"] += 1
            if not frames:
                continue
        dets = puck_dets(frames, f0, f1, PUCK)
        caml = [tuple(cam.get(str(f), [0, 0])[:2]) for f in range(f0, f1)]
        k, di, why = pick_frame(dets, W, fps, caml, min(c - f0, len(imgs) - 1), a.min_conf, a.min_dur, a.min_speed)
        if k is None:
            st["rejected"][why] = st["rejected"].get(why, 0) + 1
            continue
        img = imgs[k]
        pucks = [b for b in frames[str(f0 + k)] if int(b[5]) == PUCK]
        x, y = dets[k][di][:2]
        box = next(b for b in pucks if abs((b[0] + b[2]) / 2 - x) < 1e-3 and abs((b[1] + b[3]) / 2 - y) < 1e-3)
        r = base(img, imgsz=1280, conf=0.5, device=det.device, verbose=False)[0]
        lines = [puck_label_line(box, W, H)] + result_lines(r.boxes.cls, r.boxes.conf, r.boxes.xyxyn)
        name = f"{vid}_{f0 + k:07d}"
        cv2.imwrite(str(gdir / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        (gdir / "labels" / f"{name}.txt").write_text("\n".join(lines) + "\n")
        confs.append(dets[k][di][2])
        st["accepted"] += 1
    cap.release()
    st["mean_conf"] = round(sum(confs) / len(confs), 3) if confs else None
    (gdir / "stats.json").write_text(json.dumps(st, indent=1))
    return st


def cmd_build(a) -> int:
    from puck_detect import Detector

    games = check_fold_games(a.fold, a.games)
    if not weights_match_fold(a.weights, a.fold) and not a.allow_weights_mismatch:
        raise SystemExit(f"weights {a.weights.name} do not end with _{a.fold}; use --allow-weights-mismatch to override")
    from ultralytics import YOLO

    out = a.out.expanduser()
    det = Detector(a.weights)
    det.device = int(a.device) if str(a.device).isdigit() else a.device
    base = YOLO(str(a.base))
    for vid in games:
        t0 = time.time()
        st = build_game(vid, a.fold, det, base, a, out)
        print(f"{vid}: bursts {st['bursts']} accepted {st['accepted']} rejected {st['rejected']} "
              f"mean conf {st['mean_conf']} ({(time.time() - t0) / 60:.1f} min)")
    paths = list_images(out, a.fold)
    (out / f"self_{a.fold}_train.txt").write_text("".join(p + "\n" for p in paths))
    print(f"self_{a.fold}_train.txt: {len(paths)} images")
    return 0


def cmd_clean(a) -> int:
    out = a.out.expanduser().resolve()
    if out in (Path("/"), Path.home().resolve()) or len(out.parts) < 3:
        raise SystemExit(f"refusing to delete {out}")
    if out.exists():
        shutil.rmtree(out)
        print(f"deleted {out}")
    return 0


# ---------------------------------------------------------------- precision check (Mac, cached labeled windows)

def check_item(it, burst: float, min_conf: float, min_dur: float, min_speed: float) -> str | None:
    """Apply the acceptance rule to a 1 s burst around the label.
    Returns None (burst rejected), "neighbour" (a frame within +-0.2 s was picked, the label does not apply),
    or for a centre pick "correct", "negative" (label not visible) or "wrong" (wrong location)."""
    h = max(1, round(burst * it.fps / 2))
    lo, hi = max(0, it.i - h), min(len(it.dets), it.i + h + 1)
    dets = it.dets[lo:hi]
    cam = it.cam[lo:hi] if it.cam is not None else None
    c = it.i - lo
    k, _, _ = pick_frame(dets, it.width, it.fps, cam, c, min_conf, min_dur, min_speed)
    if k is None:
        return None
    if k != c:
        return "neighbour"
    out = track(dets, it.width, it.fps, cam, replace(DEFAULT_PARAMS, algo="chain"))
    if not it.visible:
        return "negative"
    return "correct" if is_hit(out[c], it.label_xy, it.width) else "wrong"


def precision_rows(burst: float = 1.0, min_conf: float = MIN_CONF, min_dur: float = MIN_DUR,
                   min_speed: float = MIN_SPEED) -> list[dict]:
    from puck_detect import dets_path

    fmts = {r["id"]: r["format"] for r in load_sources()}
    rows = []
    for fold, games in TEST_GAMES.items():
        for vid in games:
            p = dets_path(vid, tag=EXT_TAG.format(fold=fold))
            if not p.exists():
                print(f"{vid}: {p.name} missing, skipped")
                continue
            items = load_items(vid, json.loads(p.read_text(encoding="utf-8")), fmts.get(vid, ""))
            res = [check_item(it, burst, min_conf, min_dur, min_speed) for it in items]
            n = {k: res.count(k) for k in ("correct", "negative", "wrong", "neighbour")}
            rows.append({"fold": fold, "vid": vid, "labeled": len(items), "accepted": sum(n.values()), **n})
    return rows


def cmd_precision(a) -> int:
    rows = precision_rows(a.burst, a.min_conf, a.min_dur, a.min_speed)
    keys = ("labeled", "accepted", "correct", "negative", "wrong", "neighbour")
    tot = {k: sum(r[k] for r in rows) for k in keys}
    print("accepted = centre picks (scored) + neighbour picks (+-0.2 s, label does not apply, not scored)")
    print("game fold labeled accepted correct on-negative wrong neighbour")
    for r in rows + [{"fold": "-", "vid": "TOTAL", **tot}]:
        print(f"{r['vid']:5} {r['fold']:4} {r['labeled']:7} {r['accepted']:8} {r['correct']:7} "
              f"{r['negative']:11} {r['wrong']:5} {r['neighbour']:9}")
    scored = tot["correct"] + tot["negative"] + tot["wrong"]
    if scored:
        lo, hi = wilson(tot["correct"], scored)
        print(f"estimated precision (centre picks) {tot['correct'] / scored:.3f} (95% CI {lo:.3f}-{hi:.3f}); "
              f"on-negative {tot['negative']}, wrong-location {tot['wrong']}, neighbour picks {tot['neighbour']}")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--fold", required=True, choices=sorted(FOLD_GAMES))
    b.add_argument("--games", nargs="*", default=[])
    b.add_argument("--weights", type=Path, help="fold model (default: models/ext/puck_ft_<fold>.pt)")
    b.add_argument("--base", type=Path, default=HOME / "base.pt", help="base model for the other classes")
    b.add_argument("--device", default="0")
    b.add_argument("--every", type=float, default=10.0)
    b.add_argument("--allow-weights-mismatch", action="store_true")
    b.add_argument("--max-per-game", type=int, default=1500)
    b.add_argument("--out", type=Path, default=HOME / "self_built")
    m = sub.add_parser("merge")
    m.add_argument("--into", type=Path, required=True)
    m.add_argument("--out", type=Path, default=HOME / "self_built")
    c = sub.add_parser("clean")
    c.add_argument("--out", type=Path, default=HOME / "self_built")
    p = sub.add_parser("precision-check")
    for s in (b, p):
        s.add_argument("--burst", type=float, default=1.0)
        s.add_argument("--min-conf", type=float, default=MIN_CONF)
        s.add_argument("--min-dur", type=float, default=MIN_DUR)
        s.add_argument("--min-speed", type=float, default=MIN_SPEED)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        a.weights = a.weights or ROOT / "models" / "ext" / f"puck_ft_{a.fold}.pt"
        return cmd_build(a)
    if a.cmd == "merge":
        added = merge_into(a.into.expanduser(), a.out)
        for fold in sorted(FOLD_GAMES):
            print(f"fold {fold}: {added[fold]} lines added" if fold in added else f"fold {fold}: nothing built, skipped")
        return 0
    if a.cmd == "clean":
        return cmd_clean(a)
    return cmd_precision(a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
