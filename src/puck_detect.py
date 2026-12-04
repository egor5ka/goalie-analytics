"""Cached HockeyAI detections (puck, goalie, ...) and camera shifts for clip frames.

Runs the detector on a clip window or around labeled frames and stores every detection with conf >= 0.05.
Each cache also holds "cam": {frame: [dx, dy, response]}, the phase-correlation shift of each frame vs the
previous one (px of full width; the first frame of a window is [0, 0, 1]). Existing --start outputs are
skipped unless --force; --labeled is incremental (only newly labeled frames are detected, --force redoes
all). A labeled cache stores "half_window_s" (missing = 1.0); one with another value is rebuilt, and a
tagged run reuses an untagged base if one exists, which must have the same value. --cam-only adds or
overwrites "cam" in an existing cache (decode only, no YOLO).

Usage:
  puck_detect.py <id> --start S --seconds N                every clip frame in [S, S+N) s
      -> reports/feasibility/<id>_dets_<S>_<N>.json
  puck_detect.py <ids...> --labeled [--half-window SEC]    +-SEC (default 3) around each labeled JPG's clip frame
      -> reports/feasibility/<id>_dets_labeled.json
  e.g. .venv/bin/python src/puck_detect.py v4 --start 100 --seconds 2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from common import ROOT, clip_path, frames_dir

OUT_DIR = ROOT / "reports" / "feasibility"
WEIGHTS = ROOT / "models" / "hockeyai" / "HockeyAI_model_weight.pt"
IMGSZ = 1280
HALF_WINDOW_S = 3.0
MIN_CONF = 0.05
MATCH_RADIUS = 3
MATCH_WIDTH = 160
CAM_WIDTH = 320


def dets_path(vid: str, start: int | None = None, seconds: int | None = None, tag: str = "") -> Path:
    suffix = f"_{tag}" if tag else ""
    if start is None:
        return OUT_DIR / f"{vid}_dets_labeled{suffix}.json"
    return OUT_DIR / f"{vid}_dets_{start}_{seconds}{suffix}.json"


def jpg_index(name: str) -> int:
    """JPG number k from '<id>_00012.jpg' (frames are 1-based, one per 2 s)."""
    return int(Path(name).stem.split("_")[-1])


def pick_closest(ref: np.ndarray, candidates: list[tuple[int, np.ndarray]]) -> int:
    """Index of the candidate array with the smallest mean abs difference to ref."""
    best, best_d = candidates[0][0], float("inf")
    for idx, arr in candidates:
        d = float(np.abs(arr.astype(np.float32) - ref.astype(np.float32)).mean())
        if d < best_d:
            best, best_d = idx, d
    return best


def _small_gray(img) -> np.ndarray:
    import cv2

    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h = max(1, round(g.shape[0] * MATCH_WIDTH / g.shape[1]))
    return cv2.resize(g, (MATCH_WIDTH, h), interpolation=cv2.INTER_AREA)


def find_clip_frame(cap, jpg_file: Path, k: int, fps: float, n_frames: int) -> int:
    """Clip frame whose picture best matches the JPG, within +-3 of the time estimate."""
    import cv2

    ref = _small_gray(cv2.imread(str(jpg_file)))
    # ffmpeg fps=1/2 emits JPG k from about (k-1)*2 + 1 s (measured: +1 s minus ~1 frame on v1, v4, v5)
    est = round(((k - 1) * 2 + 1) * fps)
    lo, hi = max(0, est - MATCH_RADIUS), min(n_frames - 1, est + MATCH_RADIUS)
    cands = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    for f in range(lo, hi + 1):
        ok, frame = cap.read()
        if not ok:
            break
        cands.append((f, _small_gray(frame)))
    return pick_closest(ref, cands) if cands else min(est, n_frames - 1)


class Detector:
    def __init__(self, weights: Path = WEIGHTS) -> None:
        import torch
        from ultralytics import YOLO

        self.weights = Path(weights)
        self.model = YOLO(str(weights))
        self.device = 0 if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.names = {int(k): v.lower() for k, v in self.model.names.items()}

    def __call__(self, frame) -> list[list[float]]:
        res = self.model.predict(frame, conf=MIN_CONF, imgsz=IMGSZ, device=self.device, verbose=False)[0]
        b = res.boxes
        out = []
        for xyxy, c, cl in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()):
            out.append([round(float(v), 1) for v in xyxy] + [round(float(c), 3), int(cl)])
        return out


def cam_gray(frame) -> np.ndarray:
    """Grayscale float32 frame resized to CAM_WIDTH px wide."""
    import cv2

    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    h = max(1, round(g.shape[0] * CAM_WIDTH / g.shape[1]))
    return cv2.resize(g, (CAM_WIDTH, h), interpolation=cv2.INTER_AREA).astype(np.float32)


def cam_shift(prev: np.ndarray, cur: np.ndarray, width: float) -> list[float]:
    """[dx, dy, response] of cur vs prev (small float32 grays), dx/dy scaled to full-frame px."""
    import cv2

    win = cv2.createHanningWindow((prev.shape[1], prev.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(prev, cur, win)
    k = width / CAM_WIDTH
    return [round(float(dx) * k, 2), round(float(dy) * k, 2), round(float(resp), 3)]


def detect_range(cap, det: Detector | None, f0: int, f1: int, frames: dict[str, list],
                 cam: dict[str, list], width: float) -> None:
    """Read clip frames [f0, f1): detect (if det) and store the camera shift vs the previous frame."""
    import cv2

    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    prev = None
    for f in range(f0, f1):
        ok, frame = cap.read()
        if not ok:
            break
        if det is not None and str(f) not in frames:
            frames[str(f)] = det(frame)
        cur = cam_gray(frame)
        if str(f) not in cam:  # overlapping windows: keep the shift stored first
            cam[str(f)] = [0, 0, 1] if prev is None else cam_shift(prev, cur, width)
        prev = cur


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def new_label_names(wanted: list[str], windows: list[dict]) -> list[str]:
    """Labeled frame names (in order) that have no window yet."""
    have = {w.get("label_frame") for w in windows}
    return [n for n in wanted if n not in have]


def clip_meta(cap, det: Detector) -> dict:
    import cv2

    return {"id": None, "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0, "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "imgsz": IMGSZ, "weights": det.weights.name, "names": det.names}


def run_id(vid: str, det: Detector, out: Path, start: int, seconds: int) -> int:
    """Detect every clip frame in [start, start + seconds) s."""
    import cv2

    cap = cv2.VideoCapture(str(clip_path(vid)))
    meta = {**clip_meta(cap, det), "id": vid}
    fps, n_frames = meta["fps"], int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = round(start * fps)
    f1 = min(n_frames, f0 + round(seconds * fps))
    windows = [{"start": f0, "end": f1, "label_frame": None, "label_clip_frame": None}]
    frames: dict[str, list] = {}
    cam: dict[str, list] = {}
    detect_range(cap, det, f0, f1, frames, cam, meta["width"])
    cap.release()
    write_json(out, {**meta, "windows": windows, "frames": frames, "cam": cam})
    return len(frames)


def half_window_of(data: dict | None) -> float:
    """Half window (s) a labeled cache was built with; caches without the key are +-1 s."""
    return float((data or {}).get("half_window_s", 1.0))


def check_half_window(vid: str, out_name: str, data: dict | None, base: dict | None, base_name: str,
                      half_s: float) -> tuple[dict | None, str | None]:
    """(cache to extend or None to rebuild, error message or None) for a requested half window."""
    if base is not None and half_window_of(base) != half_s:
        return data, (f"{vid}: {base_name} has half window {half_window_of(base):g} s, not {half_s:g} s; "
                      f"rerun the untagged command with the same --half-window: "
                      f"puck_detect.py {vid} --labeled --half-window {half_s:g}")
    if data is not None and half_window_of(data) != half_s:
        print(f"{vid}: {out_name} has half window {half_window_of(data):g} s, not {half_s:g} s; rebuilding")
        return None, None
    return data, None


def run_labeled(vid: str, det: Detector, out: Path, base_path: Path | None, force: bool,
                half_s: float = HALF_WINDOW_S) -> int | None:
    """+-half_s windows around every labeled JPG, incremental: existing windows/frames/cam are kept.
    A cache built with another half window is rebuilt from scratch.

    base_path: untagged labeled cache whose windows and cam are reused (tagged runs). Returns the
    number of newly detected frames, or None if the base cache lacks windows for some labels.
    """
    import cv2
    from feas_common import read_puck_labels

    wanted = sorted(read_puck_labels(vid))
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() and not force else None
    base = json.loads(base_path.read_text(encoding="utf-8")) if base_path else None
    data, err = check_half_window(vid, out.name, data, base, base_path.name if base_path else "", half_s)
    if err:
        print(err)
        return None
    have = data["windows"] if data else []
    cap = cv2.VideoCapture(str(clip_path(vid)))
    meta = {**clip_meta(cap, det), "id": vid}
    fps, n_frames = meta["fps"], int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    new_windows: list[dict] = []
    if base is not None:
        missing = new_label_names(wanted, base["windows"])
        if missing:
            cap.release()
            print(f"{vid}: {base_path.name} has no window for {len(missing)} labeled frame(s) "
                  f"(e.g. {missing[0]}); run the untagged command first: puck_detect.py {vid} --labeled")
            return None
        todo = set(new_label_names(wanted, have))
        new_windows = [w for w in base["windows"] if w["label_frame"] in todo]
    else:
        for name in new_label_names(wanted, have):
            c = find_clip_frame(cap, frames_dir(vid) / name, jpg_index(name), fps, n_frames)
            half = round(half_s * fps)
            new_windows.append({"start": max(0, c - half), "end": min(n_frames, c + half + 1),
                                "label_frame": name, "label_clip_frame": c})
    frames: dict[str, list] = dict(data["frames"]) if data else {}
    cam: dict[str, list] = dict(data.get("cam", {})) if data else {}
    n0 = len(frames)
    for w in new_windows:
        detect_range(cap, det, w["start"], w["end"], frames, {} if base is not None else cam, meta["width"])
    cap.release()
    if base is not None:
        cam = {**cam, **base.get("cam", {})}
    result = {**(data if data else meta), "half_window_s": half_s, "windows": have + new_windows, "frames": frames, "cam": cam}
    if new_windows or data is None:
        write_json(out, result)
    return len(frames) - n0


def add_cam(out: Path) -> int:
    """Add/overwrite "cam" in an existing cache by decoding its windows (no detection)."""
    import cv2

    data = json.loads(out.read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(str(clip_path(data["id"])))
    cam: dict[str, list] = {}
    for w in data["windows"]:
        detect_range(cap, None, w["start"], w["end"], {}, cam, data["width"])
    cap.release()
    data["cam"] = cam
    write_json(out, data)
    return len(cam)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--start", type=int)
    ap.add_argument("--seconds", type=int)
    ap.add_argument("--labeled", action="store_true")
    ap.add_argument("--half-window", type=float, default=HALF_WINDOW_S, metavar="SEC",
                    help="--labeled: detect clip frame +- SEC around each label (default %(default)s)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--weights", type=Path, default=WEIGHTS, help="detector weights (default: HockeyAI base)")
    ap.add_argument("--tag", default="", help="suffix for the cache file name, e.g. A for a fine-tuned model")
    ap.add_argument("--cam-only", action="store_true", help="add camera shifts to existing caches, no YOLO")
    a = ap.parse_args(argv)
    if a.labeled:
        start = seconds = None
    else:
        if a.start is None or a.seconds is None or len(a.ids) != 1:
            ap.error("give exactly one id with --start and --seconds, or use --labeled")
        start, seconds = a.start, a.seconds

    det: Detector | None = None
    for vid in a.ids:
        out = dets_path(vid, start, seconds, a.tag)
        if a.cam_only:
            if not out.exists():
                print(f"{vid}: no {out.name}, skipped")
                continue
            t0 = time.time()
            n = add_cam(out)
            print(f"{vid}: cam for {n} frames in {time.time() - t0:.0f}s -> {out.relative_to(ROOT)}")
            continue
        if out.exists() and not a.force and not a.labeled:
            print(f"{vid}: {out.relative_to(ROOT)} exists, skipped")
            continue
        det = det or Detector(a.weights)
        t0 = time.time()
        if a.labeled:
            base = dets_path(vid) if a.tag and dets_path(vid).exists() else None
            n = run_labeled(vid, det, out, base, a.force, a.half_window)
            if n is None:
                continue
        else:
            n = run_id(vid, det, out, start, seconds)
        print(f"{vid}: {n} new frames in {time.time() - t0:.0f}s -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
