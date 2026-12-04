"""Feasibility: how well can EasyOCR read a broadcast score bar on sample frames?

    python3 src/feas_scorebar.py --select [ids]   # drag the score bar on the middle frame
    python3 src/feas_scorebar.py [ids]            # OCR all frames (default ids: v1 v2 v4)
"""

from __future__ import annotations

import csv
import json
import re
import sys

import cv2

from common import ROOT, TAGS_DIR, frames_dir, load_sources
from scorebar_parse import fmt_hms, parse_hms, parse_scorebar, clock_consistency, match_goals, score_changes

DEFAULT_IDS = ["v1", "v2", "v4"]
REGIONS_JSON = TAGS_DIR / "scorebar_regions.json"
OUT_DIR = ROOT / "reports" / "feasibility"
MODEL_DIR = ROOT / "models" / "easyocr"
N_FRAMES = 300
STEP_S = 2
UPSCALE = 2
FIT_W, FIT_H = 1280, 720


def load_regions() -> dict[str, list[int]]:
    if REGIONS_JSON.exists():
        return json.loads(REGIONS_JSON.read_text())
    return {}


def select_region(vid: str) -> list[int] | None:
    path = frames_dir(vid) / f"{vid}_{N_FRAMES // 2:05d}.jpg"
    img = cv2.imread(str(path))
    if img is None:
        print(f"{vid}: cannot read {path}")
        return None
    scale = min(FIT_W / img.shape[1], FIT_H / img.shape[0], 1.0)
    shown = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1.0 else img
    x, y, w, h = cv2.selectROI(f"{vid}: drag the score bar, ENTER to accept", shown, showCrosshair=False)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        print(f"{vid}: no region selected")
        return None
    return [round(v / scale) for v in (x, y, w, h)]


def run_select(ids: list[str]) -> None:
    regions = load_regions()
    for row in load_sources(ids):
        region = select_region(row["id"])
        if region:
            regions[row["id"]] = region
    TAGS_DIR.mkdir(exist_ok=True)
    REGIONS_JSON.write_text(json.dumps(regions, indent=1) + "\n")
    print(f"saved {REGIONS_JSON}")


def known_goals(notes: str) -> list[int]:
    m = re.search(r"goals at ((?:\d+:\d\d:\d\d\s*)+)", notes)
    return [parse_hms(t) for t in re.findall(r"\d+:\d\d:\d\d", m.group(1))] if m else []


def ocr_tokens(reader, crop) -> list[tuple[str, float, float]]:
    big = cv2.resize(crop, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
    return [(text, sum(p[0] for p in box) / len(box), float(conf)) for box, text, conf in reader.readtext(big)]


def process(reader, row: dict[str, str], region: list[int]) -> None:
    vid = row["id"]
    start = parse_hms(row["sample_start"])
    x, y, w, h = region
    out_rows, reads = [], []
    for k in range(1, N_FRAMES + 1):
        img = cv2.imread(str(frames_dir(vid) / f"{vid}_{k:05d}.jpg"))
        if img is None:
            continue
        tokens = ocr_tokens(reader, img[y:y + h, x:x + w])
        r = parse_scorebar(tokens)
        if r is not None:
            reads.append((k, r))
        out_rows.append([k, fmt_hms(start + (k - 1) * STEP_S), " | ".join(t[0] for t in tokens),
                         *(("", "", "", "", False) if r is None else (r.home, r.away, r.period, r.clock_s, r.ok))])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / f"{vid}_scorebar.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_hms", "raw_text", "home", "away", "period", "clock", "ok"])
        wr.writerows(out_rows)
    summary = summarize(row, start, len(out_rows), reads)
    (OUT_DIR / f"{vid}_scorebar.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"{vid}: read_pct={summary['read_pct']:.1f} clock_consistent_pct={summary['clock_consistent_pct']} "
          f"score_changes={len(summary['score_changes'])}" + (f" goal_match={summary['goal_match']}" if "goal_match" in summary else ""))


def summarize(row: dict[str, str], start: int, n_frames: int, reads: list) -> dict:
    cons = clock_consistency(reads, STEP_S)
    pct = cons["consistent_pct"]
    changes, rejected, rebases = score_changes(reads)
    times = [start + (k - 1) * STEP_S for k, _ in changes]
    summary = {
        "frames": n_frames,
        "read_pct": 100 * sum(r.ok for _, r in reads) / n_frames if n_frames else 0.0,
        "clock_consistent_pct": None if pct != pct else pct,
        "clock_pairs": cons["pairs"],
        "clock_jumps": cons["jumps"],
        "clock_increases": cons["increases"],
        "score_changes": [{"frame": k, "time": fmt_hms(t), "home": s[0], "away": s[1]}
                          for (k, s), t in zip(changes, times)],
        "rejected_runs": rejected,
        "rebaselines": [{"frame": k, "time": fmt_hms(start + (k - 1) * STEP_S), "home": s[0], "away": s[1]}
                        for k, s in rebases],
    }
    goals = known_goals(row["notes"])
    if goals:
        window = (start, parse_hms(row["sample_end"]))
        summary["goal_match"] = match_goals(times, goals, window)
    return summary


def run(ids: list[str]) -> None:
    regions = load_regions()
    todo = [r for r in load_sources(ids) if r["id"] in regions]
    for vid in ids:
        if vid not in regions:
            print(f"{vid}: no region; run: .venv/bin/python src/feas_scorebar.py --select {vid}")
    if not todo:
        return
    import easyocr  # lazy: heavy, and not needed for --help / tests

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    readers: dict[tuple[str, ...], object] = {}
    for row in todo:
        # Russian broadcasts (v1, v2) label periods in Cyrillic (ПЕР, П1, 1-й).
        langs = ("ru", "en") if row["format"] == "broadcast" else ("en",)
        if langs not in readers:
            readers[langs] = easyocr.Reader(list(langs), gpu=False, model_storage_directory=str(MODEL_DIR))
        process(readers[langs], row, regions[row["id"]])


def main(argv: list[str]) -> None:
    if "-h" in argv or "--help" in argv:
        print(__doc__)
        return
    if argv and argv[0] == "--select":
        run_select(argv[1:] or DEFAULT_IDS)
    else:
        run(argv or DEFAULT_IDS)


if __name__ == "__main__":
    main(sys.argv[1:])
