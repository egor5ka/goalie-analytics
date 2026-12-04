"""Overlay video: YOLO person boxes vs your labeled goalie boxes.

Writes reports/feasibility/<id>_yolo_overlay.mp4 (git-ignored, internal only):
  part 1  live:   --seconds of the sample with every YOLO person box (orange)
  part 2  labels: each labeled frame with a goalie, held --hold seconds: your box (green),
                  YOLO boxes (orange, best match thick yellow), IoU, and a 2.5x zoom inset

Usage: .venv/bin/python src/feas_overlay.py [ids] [--seconds 30] [--hold 1.5]
"""

from __future__ import annotations

import argparse
import subprocess
import sys

import cv2
import numpy as np

from common import ROOT, clip_path, load_sources
from feas_auto import HIT_IOU, HIT_IOU_LOOSE, YOLO_CONF, cleanup_weights, get_model
from feas_common import iou, pick_frames, read_labels

OUT_DIR = ROOT / "reports" / "feasibility"
OUT_H = 720
GREEN, ORANGE, YELLOW, WHITE, BLACK = (60, 220, 60), (0, 140, 255), (0, 230, 255), (255, 255, 255), (0, 0, 0)
FRAME_STEP_S = 2.0  # frames/<id>/ holds one JPG every 2 s (make_samples.py)


def persons(model, device, img) -> list[tuple[float, float, float, float, float]]:
    res = model.predict(img, classes=[0], conf=YOLO_CONF, device=device, verbose=False)[0]
    xyxy = res.boxes.xyxy.cpu().numpy()
    conf = res.boxes.conf.cpu().numpy()
    return [(*map(float, b), float(c)) for b, c in zip(xyxy, conf)]


def text(img, s, org, scale=0.9, color=WHITE):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, 5, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def box(img, b, color, t):
    x1, y1, x2, y2 = map(int, b[:4])
    cv2.rectangle(img, (x1, y1), (x2, y2), color, t)


def resize(img):
    h, w = img.shape[:2]
    return cv2.resize(img, (round(w * OUT_H / h) // 2 * 2, OUT_H), interpolation=cv2.INTER_AREA)


def verdict(v: float) -> str:
    strict = "hit" if v >= HIT_IOU else "miss"
    loose = "hit" if v >= HIT_IOU_LOOSE else "miss"
    return f"IoU {v:.2f}  strict(>={HIT_IOU}): {strict}  loose(>={HIT_IOU_LOOSE}): {loose}"


def label_frame(img, gbox, dets, name, idx, n):
    best = max(dets, key=lambda d: iou(gbox, d[:4]), default=None)
    v = iou(gbox, best[:4]) if best else 0.0
    for d in dets:
        box(img, d, ORANGE, 2)
    if best and v > 0:
        box(img, best, YELLOW, 4)
    box(img, gbox, GREEN, 3)
    # zoom inset around the goalie
    x1, y1, x2, y2 = gbox
    cx, cy, side = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 2.5
    h, w = img.shape[:2]
    ax, ay = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    bx, by = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    out = resize(img)
    crop = img[ay:by, ax:bx]
    if crop.size:
        ih = int(OUT_H * 0.55)
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * ih / crop.shape[0])), ih))
        ow = out.shape[1]
        crop = crop[:, : ow // 2]
        out[10 : 10 + crop.shape[0], ow - 10 - crop.shape[1] : ow - 10] = crop
        cv2.rectangle(out, (ow - 10 - crop.shape[1], 10), (ow - 10, 10 + crop.shape[0]), WHITE, 2)
    text(out, f"LABELED {idx}/{n}  {name}", (15, 35))
    text(out, "green = your box   yellow = best YOLO box   orange = other YOLO people", (15, OUT_H - 50), 0.7)
    text(out, verdict(v), (15, OUT_H - 18), 0.8, GREEN if v >= HIT_IOU else YELLOW if v >= HIT_IOU_LOOSE else (80, 80, 255))
    return out, v


def render(vid: str, model, device, seconds: float, hold: float) -> None:
    labels = read_labels(vid)
    labeled = [(p, labels[p.name]) for p in pick_frames(vid) if p.name in labels and labels[p.name].goalie_box]
    if not labeled:
        print(f"{vid}: no labeled goalie boxes, skipped")
        return

    # part 2 first (cheap) so part 1 can start at an interesting frame
    slides, ious = [], []
    for i, (p, lab) in enumerate(labeled, 1):
        img = cv2.imread(str(p))
        s, v = label_frame(img, lab.goalie_box, persons(model, device, img), p.name, i, len(labeled))
        slides.append(s)
        ious.append(v)
    # start live part 2 s before the first "loose hit, strict miss" frame (else the first labeled frame)
    pick = next((i for i, v in enumerate(ious) if HIT_IOU_LOOSE <= v < HIT_IOU), 0)
    frame_no = int(labeled[pick][0].stem.rsplit("_", 1)[-1])
    start = max(0.0, (frame_no - 1) * FRAME_STEP_S + 1.0 - 2.0)  # JPG k is at about (k-1)*2 + 1 s

    cap = cv2.VideoCapture(str(clip_path(vid)))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    ok, first = cap.read()
    if not ok:
        print(f"{vid}: cannot read {clip_path(vid)}")
        return
    ow = resize(first).shape[1]
    out_path = OUT_DIR / f"{vid}_yolo_overlay.mp4"
    tmp = out_path.with_suffix(".tmp.mp4")
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ow}x{OUT_H}",
         "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)],
        stdin=subprocess.PIPE,
    )
    frame, n_live = first, int(seconds * fps)
    for k in range(n_live):
        if k:
            ok, frame = cap.read()
            if not ok:
                break
        dets = persons(model, device, frame)
        for d in dets:
            box(frame, d, ORANGE, 3)
            text(frame, f"{d[4]:.2f}", (int(d[0]), int(d[1]) - 6), 0.7, ORANGE)
        o = resize(frame)
        text(o, f"LIVE  {vid}  sample +{start + k / fps:5.1f}s   orange = YOLO person (conf)", (15, 35))
        ff.stdin.write(o.tobytes())
    cap.release()
    for s in slides:
        s = s if s.shape[1] == ow else cv2.resize(s, (ow, OUT_H))
        for _ in range(int(hold * fps)):
            ff.stdin.write(s.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        print(f"{vid}: ffmpeg failed")
        return
    tmp.replace(out_path)
    strict = sum(v >= HIT_IOU for v in ious)
    loose = sum(v >= HIT_IOU_LOOSE for v in ious)
    print(f"{vid}: {out_path.relative_to(ROOT)}  live {seconds:.0f}s from +{start:.0f}s, "
          f"{len(slides)} labeled frames (strict {strict}, loose {loose})")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--seconds", type=float, default=30.0, help="length of the live part")
    ap.add_argument("--hold", type=float, default=1.5, help="seconds per labeled frame")
    a = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model, device = get_model()
    try:
        for row in load_sources(a.ids or None):
            render(row["id"], model, device, a.seconds, a.hold)
    finally:
        cleanup_weights()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
