"""Automatic feasibility measurements: YOLO person hits, camera motion, sharpness, puck near net.

Usage: .venv/bin/python src/feas_auto.py [ids]
Writes reports/feasibility/<id>_auto.json for each id.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from common import ROOT, TAGS_DIR, clip_path, frames_dir, load_sources
from feas_common import FrameLabel, iou, pick_frames, read_labels

OUT_DIR = ROOT / "reports" / "feasibility"
MODEL_PATH = ROOT / "models" / "yolo11m.pt"
SCOREBAR_REGIONS = TAGS_DIR / "scorebar_regions.json"

YOLO_CONF = 0.25
HIT_IOU = 0.5
HIT_IOU_LOOSE = 0.3
STILL_PCT = 0.5          # a pair with center motion under this (% of width) is "still"
FIXED_STILL_SHARE = 80.0  # still pairs % at or above -> fixed
MOVING_STILL_SHARE = 20.0  # still pairs % at or below -> moving; between -> mixed/cuts
MIN_INLIERS = 30
MIN_INLIER_RATIO = 0.3
SHORT_GAP_PAIRS = 20
NEAR_NET_FACTOR = 2.0
MOTION_WIDTH = 640
EDGE_MASK_FRAC = 0.08
ORB_FEATURES = 1000
PUCK_DEFINITION = (
    f"puck_near_goalie: share of frames with a visible goalie box where puck_visible=1 and the puck is within "
    f"{NEAR_NET_FACTOR:g} x goalie box height of the goalie box center; puck_visible: share of all labeled frames"
)

Box = tuple[float, float, float, float]


# ---------- pure helpers ----------

def center_motion_pct(matrix, width: float, height: float) -> float:
    """Displacement of the frame center under a 2x3 affine matrix, as percent of width.

    Zoom and rotation about the center therefore count as ~0 pan.
    """
    m = np.asarray(matrix, dtype=float)
    c = np.array([width / 2.0, height / 2.0, 1.0])
    d = m @ c - c[:2]
    return float(math.hypot(d[0], d[1]) / width * 100.0)


def pair_is_valid(n_inliers: int, n_matches: int) -> bool:
    return n_inliers >= MIN_INLIERS and n_matches > 0 and n_inliers / n_matches >= MIN_INLIER_RATIO


def still_pairs_pct(valid_motions: list[float], n_pairs: int) -> float | None:
    """Valid pairs with motion < STILL_PCT as a percent of ALL pairs (invalid ones count against)."""
    if n_pairs <= 0:
        return None
    return 100.0 * sum(m < STILL_PCT for m in valid_motions) / n_pairs


def classify_camera(still_pct: float | None) -> str:
    if still_pct is None:
        return "unknown"
    if still_pct >= FIXED_STILL_SHARE:
        return "fixed"
    if still_pct <= MOVING_STILL_SHARE:
        return "moving"
    return "mixed/cuts"


def puck_near_net(box: Box | None, puck_xy, puck_visible: bool, factor: float = NEAR_NET_FACTOR) -> bool:
    """True if the puck is visible and within factor x box height of the box center."""
    if box is None or puck_xy is None or not puck_visible:
        return False
    h = box[3] - box[1]
    if h <= 0:
        return False
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return math.hypot(puck_xy[0] - cx, puck_xy[1] - cy) <= factor * h


def kn(k: int, n: int) -> dict:
    return {"k": k, "n": n, "pct": None if n == 0 else 100.0 * k / n}


def puck_counts(labels: list[FrameLabel]) -> dict:
    """puck_visible k/n over all labeled frames; near_goalie k/n over frames with a visible goalie box."""
    with_box = [lab for lab in labels if lab.goalie_visible and lab.goalie_box]
    near = sum(puck_near_net(lab.goalie_box, lab.puck_xy, lab.puck_visible) for lab in with_box)
    return {
        "definition": PUCK_DEFINITION,
        "puck_visible": kn(sum(lab.puck_visible for lab in labels), len(labels)),
        "near_goalie": kn(near, len(with_box)),
    }


def summarize(values: list[float]) -> dict:
    """Median, p10, p90 of a list; None values when empty."""
    if not values:
        return {"median": None, "p10": None, "p90": None, "n": 0}
    a = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(a)),
        "p10": float(np.percentile(a, 10)),
        "p90": float(np.percentile(a, 90)),
        "n": len(values),
    }


def best_iou(box: Box, persons: list[Box]) -> float:
    return max((iou(box, p) for p in persons), default=0.0)  # type: ignore[arg-type]


# ---------- image-dependent parts ----------

def load_regions() -> dict:
    if not SCOREBAR_REGIONS.exists():
        return {}
    return json.loads(SCOREBAR_REGIONS.read_text(encoding="utf-8"))


def motion_mask(shape: tuple[int, int], orig_size: tuple[int, int], region: list | None):
    """uint8 mask (255 = usable) at the downscaled shape (h, w)."""
    h, w = shape
    mask = np.full((h, w), 255, np.uint8)
    edge = int(round(h * EDGE_MASK_FRAC))
    mask[:edge] = 0
    mask[h - edge:] = 0
    if region:
        sx, sy = w / orig_size[0], h / orig_size[1]
        x, y, rw, rh = region
        mask[max(0, int(y * sy)):int(math.ceil((y + rh) * sy)),
             max(0, int(x * sx)):int(math.ceil((x + rw) * sx))] = 0
    return mask


def load_gray_small(path: Path):
    """(gray image downscaled to MOTION_WIDTH wide, original (w, h)) or None."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    h, w = img.shape
    if w > MOTION_WIDTH:
        img = cv2.resize(img, (MOTION_WIDTH, round(h * MOTION_WIDTH / w)), interpolation=cv2.INTER_AREA)
    return img, (w, h)


def laplacian_var(gray) -> float:
    import cv2

    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def pair_motion(orb, matcher, a, b, mask) -> tuple[str, float | None]:
    """('ok', center motion %) for a valid pair, ('invalid', None) if too few inliers, ('failed', None) otherwise."""
    import cv2

    ka, da = orb.detectAndCompute(a, mask)
    kb, db = orb.detectAndCompute(b, mask)
    if da is None or db is None or len(ka) < 3 or len(kb) < 3:
        return "failed", None
    matches = matcher.match(da, db)
    if len(matches) < 3:
        return "failed", None
    pa = np.float32([ka[m.queryIdx].pt for m in matches])
    pb = np.float32([kb[m.trainIdx].pt for m in matches])
    mat, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC)
    if mat is None or inl is None:
        return "failed", None
    if not pair_is_valid(int(inl.sum()), len(matches)):
        return "invalid", None
    return "ok", center_motion_pct(mat, a.shape[1], a.shape[0])


def _small_gray(img):
    import cv2

    h, w = img.shape
    if w > MOTION_WIDTH:
        img = cv2.resize(img, (MOTION_WIDTH, round(h * MOTION_WIDTH / w)), interpolation=cv2.INTER_AREA)
    return img, (w, h)


def video_motion_and_sharpness(vid: str, region: list | None) -> dict:
    import cv2

    files = sorted(frames_dir(vid).glob("*.jpg"))
    orb = cv2.ORB_create(ORB_FEATURES)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    motions: list[float] = []
    sharp: list[float] = []
    failed = invalid = n_pairs = 0
    prev = None
    mask = None
    for f in files:
        loaded = load_gray_small(f)
        if loaded is None:
            prev = None
            continue
        gray, orig = loaded
        sharp.append(laplacian_var(gray))
        if mask is None or mask.shape != gray.shape:
            mask = motion_mask(gray.shape, orig, region)
        if prev is not None:
            n_pairs += 1
            status, m = pair_motion(orb, matcher, prev, gray, mask)
            if status == "ok":
                motions.append(m)
            elif status == "invalid":
                invalid += 1
            else:
                failed += 1
        prev = gray
    s = summarize(motions)
    still = still_pairs_pct(motions, n_pairs)
    return {
        "n_frames": len(files),
        "n_pairs": n_pairs,
        "valid_pairs": len(motions),
        "invalid_pairs": invalid,
        "failed_pairs": failed,
        "median_pct": s["median"],
        "p90_pct": s["p90"],
        "still_pairs_pct": still,
        "camera": classify_camera(still),
        "sharpness_median": float(np.median(sharp)) if sharp else None,
    }


def short_gap_motion(vid: str, region: list | None, n_pairs: int = SHORT_GAP_PAIRS) -> dict:
    """Center motion % between consecutive video frames, at evenly spaced times in the sample clip."""
    import cv2

    out = {"n_pairs": 0, "valid_pairs": 0, "median_pct": None}
    path = clip_path(vid)
    cap = cv2.VideoCapture(str(path)) if path.exists() else None
    if cap is None or not cap.isOpened():
        return out
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 2:
        return out
    orb = cv2.ORB_create(ORB_FEATURES)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    starts = np.linspace(0, total - 2, n_pairs).round().astype(int).tolist()
    motions: list[float] = []
    mask = None
    for i in dict.fromkeys(starts):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok1, f1 = cap.read()
        ok2, f2 = cap.read()
        if not (ok1 and ok2):
            continue
        out["n_pairs"] += 1
        g1, orig = _small_gray(cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY))
        g2, _ = _small_gray(cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY))
        if mask is None:
            mask = motion_mask(g1.shape, orig, region)
        status, m = pair_motion(orb, matcher, g1, g2, mask)
        if status == "ok":
            motions.append(m)
    cap.release()
    out["valid_pairs"] = len(motions)
    out["median_pct"] = float(np.median(motions)) if motions else None
    return out


def get_model():
    import torch
    from ultralytics import YOLO

    MODEL_PATH.parent.mkdir(exist_ok=True)
    model = YOLO(str(MODEL_PATH))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return model, device


def cleanup_weights() -> None:
    """Move a stray yolo11m.pt from the repo root or src/ into models/ (never looks outside ROOT)."""
    for d in (ROOT, ROOT / "src"):
        stray = d / "yolo11m.pt"
        if stray.exists() and stray.resolve() != MODEL_PATH.resolve():
            if MODEL_PATH.exists():
                stray.unlink()
            else:
                shutil.move(str(stray), str(MODEL_PATH))


def detect_persons(model, device: str, paths: list[Path]) -> dict[str, list[Box]]:
    out: dict[str, list[Box]] = {}
    for p in paths:
        res = model.predict(str(p), classes=[0], conf=YOLO_CONF, device=device, verbose=False)[0]
        out[p.name] = [tuple(map(float, b)) for b in res.boxes.xyxy.cpu().numpy()]
    return out


def goalie_crop_sharpness(vid: str, labels: dict[str, FrameLabel]) -> float | None:
    import cv2

    vals = []
    for name, lab in labels.items():
        if not (lab.goalie_visible and lab.goalie_box):
            continue
        img = cv2.imread(str(frames_dir(vid) / name), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        x1, y1, x2, y2 = lab.goalie_box
        crop = img[max(0, y1):y2, max(0, x1):x2]
        if crop.size:
            vals.append(laplacian_var(crop))
    return float(np.median(vals)) if vals else None


def split_labeled(vid: str, labels: dict[str, FrameLabel]) -> tuple[list[Path], list[str]]:
    """(existing labeled frame paths, labeled names whose file is missing)."""
    present, missing = [], []
    for name in sorted(labels):
        p = frames_dir(vid) / name
        (present if p.exists() else missing).append(p if p.exists() else name)
    return present, missing  # type: ignore[return-value]


def yolo_stats(labels: dict[str, FrameLabel], persons: dict[str, list[Box]]) -> dict:
    """Per-frame best IoU and recall at HIT_IOU / HIT_IOU_LOOSE over visible goalie frames with a box
    whose file was processed (a name present in persons)."""
    frames = []
    for name, lab in sorted(labels.items()):
        if name not in persons or not (lab.goalie_visible and lab.goalie_box):
            continue
        bi = best_iou(lab.goalie_box, persons[name])
        frames.append({"frame": name, "goalie_height": lab.goalie_box[3] - lab.goalie_box[1],
                       "best_iou": bi, "hit": bi >= HIT_IOU, "hit_loose": bi >= HIT_IOU_LOOSE})
    ious = [f["best_iou"] for f in frames]
    return {
        "frames": frames,
        "recall_iou_0.5": kn(sum(f["hit"] for f in frames), len(frames)),
        "recall_iou_0.3": kn(sum(f["hit_loose"] for f in frames), len(frames)),
        "median_best_iou": float(np.median(ious)) if ious else None,
    }


def measure(vid: str, model, device: str) -> dict:
    labels = read_labels(vid)
    if labels:
        paths, unmatched = split_labeled(vid, labels)
    else:
        paths, unmatched = pick_frames(vid), []
    persons = detect_persons(model, device, paths)
    heights = [b[3] - b[1] for boxes in persons.values() for b in boxes]
    regions = load_regions()
    region = regions.get(vid)
    motion = video_motion_and_sharpness(vid, region)
    motion["short_gap"] = short_gap_motion(vid, region)
    yolo = {
        "model": MODEL_PATH.name, "conf": YOLO_CONF, "hit_iou": HIT_IOU, "hit_iou_loose": HIT_IOU_LOOSE,
        "n_frames_run": len(paths),
        "unmatched_labels": len(unmatched),
        "unmatched_label_names": unmatched,
        "person_heights": summarize(heights),
        "person_heights_px": [round(h, 1) for h in heights],
    }
    if labels:
        yolo.update(yolo_stats(labels, persons))
        gh = [f["goalie_height"] for f in yolo["frames"]]
        yolo["goalie_height_median"] = float(np.median(gh)) if gh else None
    else:
        yolo.update({"frames": None, "recall_iou_0.5": None, "recall_iou_0.3": None,
                     "median_best_iou": None, "goalie_height_median": None})
    return {
        "id": vid,
        "labeled": bool(labels),
        "yolo": yolo,
        "camera_motion": motion,
        "sharpness": {
            "frame_median": motion["sharpness_median"],
            "goalie_crop_median": goalie_crop_sharpness(vid, labels) if labels else None,
        },
        "puck": puck_counts(list(labels.values())) if labels else None,
    }


def main(argv: list[str]) -> int:
    rows = load_sources(argv or None)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model, device = get_model()
    cleanup_weights()
    for row in rows:
        vid = row["id"]
        t0 = time.time()
        result = measure(vid, model, device)
        result["format"] = row.get("format", "")
        (OUT_DIR / f"{vid}_auto.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        cam, ph = result["camera_motion"], result["yolo"]["person_heights"]
        print(f"{vid}: camera={cam['camera']} still={cam['still_pairs_pct']} median_motion={cam['median_pct']} "
              f"valid={cam['valid_pairs']}/{cam['n_pairs']} invalid={cam['invalid_pairs']} failed={cam['failed_pairs']} "
              f"1frame_median={cam['short_gap']['median_pct']} "
              f"person_h_median={ph['median']} sharp={result['sharpness']['frame_median']} "
              f"({time.time() - t0:.0f}s)")
    cleanup_weights()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
