"""Phase 0 feasibility report: one table per video + goalie crop grids.

Usage: .venv/bin/python src/feas_report.py
Writes reports/feasibility.md and reports/feasibility/<id>_goalie_crops.jpg.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from statistics import median

import numpy as np

from common import ROOT, frames_dir, load_sources
from feas_auto import puck_counts
from feas_common import FrameLabel, read_labels

REPORT_DIR = ROOT / "reports"
FEAS_DIR = REPORT_DIR / "feasibility"
REPORT_MD = REPORT_DIR / "feasibility.md"

# thresholds for the "What this means" section
SMALL_GOALIE_PX = 80       # median goalie height below this -> OCR / pose hard
YOLO_OK_PCT = 80.0         # YOLO recall (IoU>=0.5) at or above this -> pretrained detection is enough to start
NUMBER_LOW_PCT = 30.0      # number readable % below this -> jersey number is not a usable cue
CLOCK_RELIABLE_PCT = 90.0  # clock consistent % at or above this -> score bar is a reliable clock
BORDERLINE_FRAMES = 2      # a k/n value within this many frames of a threshold is flagged borderline
LABEL_SPACING_S = 20       # 30 labeled frames over a 10 minute sample

# formats where a score bar file is expected
SCOREBAR_FORMATS = {"broadcast"}
FORMATS = ["broadcast", "fixed", "tracking", "behind_net"]

# crop grid layout
GRID_COLS = 6
CROP_H = 160
CELL_W = 160
CAPTION_H = 24
PAD_FRAC = 0.10

NA = "–"
NOT_LABELED = "not labeled"
NOT_RUN = "not run"

COLUMNS = [
    "id", "format", "goalie visible", "median goalie height (px)",
    "YOLO person recall on goalie box (IoU≥0.5 / ≥0.3)", "number readable", "puck visible",
    "puck within 2 goalie heights", "camera (still pairs %, 1-frame motion %)", "sharpness",
    "score bar read", "clock consistent", "goals matched",
]


# ---------- pure helpers ----------

def pct(num: int, den: int) -> float | None:
    """Percent, or None when the denominator is zero."""
    return None if den <= 0 else 100.0 * num / den


def fmt_pct(v: float | None, missing: str) -> str:
    return missing if v is None or v != v else f"{v:.0f}%"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval (lo, hi) as fractions; (0, 1) when n == 0."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def fmt_kn(k: int | None, n: int | None, missing: str = NOT_LABELED, ci: bool = True) -> str:
    """'24/30 (80%, 95% CI 63–90%)' style cell; `missing` when n is 0/None."""
    if not n or k is None:
        return missing
    p = round(100 * k / n)
    if not ci:
        return f"{k}/{n} ({p}%)"
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({p}%, 95% CI {round(100 * lo)}–{round(100 * hi)}%)"


def borderline(k: int | None, n: int | None, thr_pct: float, margin: int = BORDERLINE_FRAMES) -> bool:
    """True if k is within `margin` frames of the count that sits exactly at thr_pct of n."""
    if not n or k is None:
        return False
    return abs(k - thr_pct / 100 * n) <= margin


def label_stats(labels: dict[str, FrameLabel]) -> dict:
    """Counts and percentages derived from the labels alone."""
    vals = list(labels.values())
    visible = [lab for lab in vals if lab.goalie_visible]
    heights = [lab.goalie_box[3] - lab.goalie_box[1] for lab in visible if lab.goalie_box]
    readable = sum(lab.number_readable for lab in visible)
    return {
        "n_labeled": len(vals),
        "n_visible": len(visible),
        "visible_pct": pct(len(visible), len(vals)),
        "height_median": float(median(heights)) if heights else None,
        "n_readable": readable,
        "number_pct": pct(readable, len(visible)),
    }


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def collect_metrics(vid: str, fmt: str, labels: dict[str, FrameLabel], auto: dict | None,
                    scorebar: dict | None) -> dict:
    """All numbers for one video; None means not available (see format_row for wording)."""
    ls = label_stats(labels)
    puck = puck_counts(list(labels.values())) if labels else None
    m = {"id": vid, "format": fmt, "labeled": bool(labels), "auto": auto is not None, **ls,
         "yolo05": None, "yolo03": None, "camera": None, "still_pct": None,
         "short_gap_pct": None, "sharp": None, "sharp_crop": None, "read_pct": None, "clock_pct": None,
         "goal_match": None, "scorebar": scorebar is not None,
         "puck_visible": puck and puck["puck_visible"], "puck_near": puck and puck["near_goalie"]}
    if auto:
        y, c = auto.get("yolo") or {}, auto.get("camera_motion") or {}
        m["yolo05"], m["yolo03"] = y.get("recall_iou_0.5"), y.get("recall_iou_0.3")
        m["camera"], m["still_pct"] = c.get("camera"), c.get("still_pairs_pct")
        m["short_gap_pct"] = (c.get("short_gap") or {}).get("median_pct")
        m["sharp"] = (auto.get("sharpness") or {}).get("frame_median")
        m["sharp_crop"] = (auto.get("sharpness") or {}).get("goalie_crop_median")
    if scorebar:
        m["read_pct"], m["clock_pct"] = scorebar.get("read_pct"), scorebar.get("clock_consistent_pct")
        m["goal_match"] = scorebar.get("goal_match")
    return m


def _kn_of(d: dict | None, missing: str, ci: bool = True) -> str:
    return missing if not d else fmt_kn(d.get("k"), d.get("n"), missing, ci)


def format_row(m: dict) -> list[str]:
    """Table cells for one video, with 'not labeled' / 'not run' / '–' for missing inputs."""
    fmt, lab = m["format"], NOT_LABELED
    visible = fmt_kn(m["n_visible"], m["n_labeled"])
    height = lab if m["height_median"] is None else f"{m['height_median']:.0f}"
    number = fmt_kn(m["n_readable"], m["n_visible"])

    if not m["auto"]:
        yolo = camera = sharp = NOT_RUN
    else:
        yolo = f"{_kn_of(m['yolo05'], lab)} / {_kn_of(m['yolo03'], lab, ci=False)}" if m["yolo05"] else lab
        if m["camera"] is None or m["still_pct"] is None:
            camera = NOT_RUN
        else:
            gap = "n/a" if m["short_gap_pct"] is None else f"{m['short_gap_pct']:.1f}%"
            camera = f"{m['camera']} (still {m['still_pct']:.0f}%, 1-frame {gap})"
        if m["sharp"] is None:
            sharp = NOT_RUN
        else:
            crop = "n/a" if m["sharp_crop"] is None else f"{m['sharp_crop']:.0f}"
            sharp = f"{m['sharp']:.0f} ({crop})"

    puck_vis, puck_near = _kn_of(m["puck_visible"], lab), _kn_of(m["puck_near"], lab)

    if m["scorebar"]:
        read = fmt_pct(m["read_pct"], NA)
        clock = fmt_pct(m["clock_pct"], NA)  # NaN / None clock -> not applicable
        gm = m["goal_match"]
        goals = NA if not gm else (f"{gm.get('matched')}/{gm.get('known_in_window')} "
                                   f"(misses {gm.get('misses')}, FP {gm.get('false_positives')})")
    elif fmt in SCOREBAR_FORMATS:
        read = clock = goals = NOT_RUN
    else:
        read = clock = goals = NA

    return [m["id"], fmt, visible, height, yolo, number, puck_vis, puck_near, camera, sharp,
            read, clock, goals]


def render_table(rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join(["---"] * len(COLUMNS)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _agg(ms: list[dict], key: str) -> float | None:
    vals = [m[key] for m in ms if m.get(key) is not None and m[key] == m[key]]
    return float(median(vals)) if vals else None


def _pool(ms: list[dict], key: str) -> tuple[int, int]:
    """Sum k and n of {'k','n'} dicts over videos."""
    ds = [m[key] for m in ms if m.get(key)]
    return sum(d["k"] for d in ds), sum(d["n"] for d in ds)


def what_this_means(fmt: str, ms: list[dict]) -> list[str]:
    """Rule-based bullets for one format from the per-video metrics."""
    if not ms:
        return ["No videos of this format."]
    out: list[str] = []
    h, clock = _agg(ms, "height_median"), _agg(ms, "clock_pct")
    yk, yn = _pool(ms, "yolo05")
    nk, nn = sum(m["n_readable"] for m in ms), sum(m["n_visible"] for m in ms)
    cams = [(m["id"], m["camera"], m.get("still_pct")) for m in ms if m.get("camera")]
    if h is not None:
        if h < SMALL_GOALIE_PX:
            out.append(f"Looks hard: median goalie height {h:.0f} px < {SMALL_GOALIE_PX} px, "
                       "jersey OCR and pose look hard.")
        else:
            out.append(f"Looks easy: median goalie height {h:.0f} px >= {SMALL_GOALIE_PX} px, "
                       "enough pixels to try jersey OCR and pose.")
    if yn:
        y = 100 * yk / yn
        tag = " (borderline)" if borderline(yk, yn, YOLO_OK_PCT) else ""
        if y >= YOLO_OK_PCT:
            out.append(f"Looks easy: YOLO recall at IoU 0.5 is {yk}/{yn} ({y:.0f}%) >= {YOLO_OK_PCT:.0f}%, "
                       f"pretrained detection is enough to start{tag}.")
        else:
            out.append(f"Looks hard: YOLO recall at IoU 0.5 is {yk}/{yn} ({y:.0f}%) < {YOLO_OK_PCT:.0f}%, "
                       f"needs fine-tuning or a goalie-specific detector{tag}.")
    if nn and 100 * nk / nn < NUMBER_LOW_PCT:
        tag = " (borderline)" if borderline(nk, nn, NUMBER_LOW_PCT) else ""
        out.append(f"Looks hard: number readable {nk}/{nn} ({100 * nk / nn:.0f}%) < {NUMBER_LOW_PCT:.0f}%, "
                   f"goalie change by jersey needs another cue{tag}.")
    elif nn and borderline(nk, nn, NUMBER_LOW_PCT):
        out.append(f"Looks easy: number readable {nk}/{nn} ({100 * nk / nn:.0f}%) >= {NUMBER_LOW_PCT:.0f}% "
                   "(borderline).")
    if cams:
        desc = ", ".join(f"{i} {c}" + ("" if s is None else f" (still {s:.0f}%)") for i, c, s in cams)
        kinds = {c for _, c, _ in cams}
        if kinds == {"fixed"}:
            out.append(f"Looks easy: fixed camera ({desc}), stable geometry for positioning.")
        elif kinds == {"moving"}:
            out.append(f"Looks hard: {desc}; needs rink registration before positioning.")
        else:
            out.append(f"Looks hard: camera not consistently fixed ({desc}); needs cut detection and "
                       "rink registration before positioning.")
    if clock is not None:
        if clock >= CLOCK_RELIABLE_PCT:
            out.append(f"Looks easy: clock consistent {clock:.0f}% >= {CLOCK_RELIABLE_PCT:.0f}%, "
                       "the score bar is a reliable event clock.")
        else:
            out.append(f"Looks hard: clock consistent {clock:.0f}% < {CLOCK_RELIABLE_PCT:.0f}%, "
                       "the score bar is not yet a reliable event clock.")
    return out or ["Not enough data yet (labels / auto measurements missing)."]


def definitions(ms: list[dict]) -> str:
    def n(key: str, sub: str | None = None) -> str:
        parts = []
        for m in ms:
            v = m.get(key)
            v = (v or {}).get(sub, 0) if sub else v
            parts.append(f"{m['id']}={v or 0}")
        return ", ".join(parts)

    return "\n".join([
        f"- **goalie visible**: labeled frames with goalie_visible=1 / labeled frames (n labeled: {n('n_labeled')}). "
        f"Labeled frames are about {LABEL_SPACING_S} s apart, so they rarely catch shot moments. "
        "Intervals are 95% Wilson score intervals.",
        "- **median goalie height (px)**: median of (y2 - y1) of the labeled goalie box over visible frames with a "
        f"box, original pixels (n visible: {n('n_visible')}).",
        "- **YOLO person recall on goalie box**: among visible frames with a goalie box, share where the best IoU "
        "against any YOLO11m person box (conf 0.25, labeled frames only) is >= 0.5, then >= 0.3 "
        f"(n: {n('yolo05', 'n')}).",
        "- **number readable**: number_readable=1 / goalie-visible frames, judged at the labeling tool's view scale "
        f"(1080p frames are shown at about 0.83x) (n visible: {n('n_visible')}).",
        f"- **puck visible**: puck_visible=1 / all labeled frames (n: {n('n_labeled')}).",
        "- **puck within 2 goalie heights**: among visible-goalie frames with a box, puck_visible=1 and the puck "
        f"within 2 x goalie box height of the box center (n: {n('puck_near', 'n')}).",
        "- **camera**: ORB (1000 features) + RANSAC partial affine between consecutive frames 2 s apart (640 px "
        "wide, grayscale, score bar and top/bottom 8% masked); motion is the displacement of the frame center as "
        "% of width. A pair is valid with >= 30 RANSAC inliers and inlier ratio >= 0.3. Still pairs % = valid "
        "pairs with motion < 0.5% / all 299 pairs; `fixed` if >= 80%, `moving` if <= 20%, else `mixed/cuts`. "
        "1-frame = median center motion over about 20 consecutive-frame pairs of the video clip.",
        "- **sharpness**: median Laplacian variance of grayscale frames downscaled to 640 px wide (all 300 frames); "
        "in brackets the median over labeled goalie crops at original resolution.",
        "- **score bar read**: `read_pct` from `<id>_scorebar.json` (shown whenever the file exists).",
        "- **clock consistent**: `clock_consistent_pct` from `<id>_scorebar.json`; `–` when it is undefined.",
        "- **goals matched**: matched / known goals in the sample window (misses, false positives) from "
        "`goal_match` in `<id>_scorebar.json`.",
        f"- A value is **borderline** when it is within {BORDERLINE_FRAMES} frames of a threshold used under "
        "\"What this means\" (YOLO >= 80%, number readable < 30%).",
        "- `–` = not applicable; `not labeled` = no labels; `not run` = input file missing.",
    ])


def build_markdown(ms: list[dict]) -> str:
    parts = ["# Phase 0 feasibility report", "", render_table([format_row(m) for m in ms]), "",
             "## Definitions", "", definitions(ms), "", "## What this means", ""]
    for fmt in FORMATS:
        sub = [m for m in ms if m["format"] == fmt]
        parts += [f"### {fmt}", ""] + [f"- {b}" for b in what_this_means(fmt, sub)] + [""]
    return "\n".join(parts)


# ---------- crop grid (OpenCV only) ----------

def pad_box(box: tuple[int, int, int, int], width: int, height: int,
            frac: float = PAD_FRAC) -> tuple[int, int, int, int]:
    """Grow a box by frac of its size on each side, clipped to the image."""
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * frac, (y2 - y1) * frac
    return (max(0, int(x1 - px)), max(0, int(y1 - py)),
            min(width, int(np.ceil(x2 + px))), min(height, int(np.ceil(y2 + py))))


def grid_size(n: int, cols: int = GRID_COLS) -> tuple[int, int]:
    """(height, width) in px of the grid for n crops."""
    rows = max(1, -(-n // cols))
    return rows * (CROP_H + CAPTION_H), cols * CELL_W


def make_grid(crops: list[tuple[np.ndarray, str]], cols: int = GRID_COLS) -> np.ndarray:
    """Lay out (BGR crop, caption) cells; each crop is resized to CROP_H tall (shrunk if wider than a cell)."""
    import cv2

    h, w = grid_size(len(crops), cols)
    grid = np.zeros((h, w, 3), np.uint8)
    for i, (img, caption) in enumerate(crops):
        r, c = divmod(i, cols)
        y0, x0 = r * (CROP_H + CAPTION_H), c * CELL_W
        ih, iw = img.shape[:2]
        scale = min(CROP_H / ih, CELL_W / iw)
        nw, nh = max(1, round(iw * scale)), max(1, round(ih * scale))
        small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        grid[y0:y0 + nh, x0:x0 + nw] = small
        cv2.putText(grid, caption, (x0 + 4, y0 + CROP_H + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return grid


def crop_caption(name: str, lab: FrameLabel) -> str:
    stem = Path(name).stem
    num = stem.rsplit("_", 1)[-1]
    return f"{num} #" if lab.number_readable else num


def save_crop_grid(vid: str, labels: dict[str, FrameLabel]) -> Path | None:
    import cv2

    crops = []
    for name, lab in sorted(labels.items()):
        if not (lab.goalie_visible and lab.goalie_box):
            continue
        img = cv2.imread(str(frames_dir(vid) / name))
        if img is None:
            continue
        x1, y1, x2, y2 = pad_box(lab.goalie_box, img.shape[1], img.shape[0])
        crop = img[y1:y2, x1:x2]
        if crop.size:
            crops.append((crop, crop_caption(name, lab)))
    if not crops:
        return None
    FEAS_DIR.mkdir(parents=True, exist_ok=True)
    out = FEAS_DIR / f"{vid}_goalie_crops.jpg"
    cv2.imwrite(str(out), make_grid(crops), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out


def main() -> int:
    ms = []
    for row in load_sources():
        vid = row["id"]
        labels = read_labels(vid)
        m = collect_metrics(
            vid, row["format"], labels,
            load_json(FEAS_DIR / f"{vid}_auto.json"),
            load_json(FEAS_DIR / f"{vid}_scorebar.json"),
        )
        ms.append(m)
        if labels:
            save_crop_grid(vid, labels)
    REPORT_DIR.mkdir(exist_ok=True)
    REPORT_MD.write_text(build_markdown(ms), encoding="utf-8")
    print(f"wrote {REPORT_MD} ({len(ms)} videos)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
