"""Puck-only labeling GUI: 60 extra frames per video (not the 30 from feas_label.py) -> tags/puck_<id>.csv.

Click = puck here; S = puck not visible; U = unsure (occluded / can't tell); B/Left = back;
N/Right = next without change; Q/Esc = save and quit. No model detections are shown (keeps labels unbiased).
Usage: .venv/bin/python src/label_puck.py [--n 60] [v1 v2 ...]
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from common import frames_dir, load_sources
from feas_common import FrameLabel, Point, pick_frames, read_puck_file, write_puck_file
from feas_label import normalize_key, to_orig, view_scale

WINDOW = "label_puck"
N_QUEUE = 60
ZOOM = 4
REGION = 50  # original pixels per side shown in the magnifier (50 * 4 = 200 px inset)
MARGIN = 10

HELP = [
    "click: puck here | S: not visible | U: unsure | B/Left: back",
    "N/Right: next (no change) | Q/Esc: save and quit",
]


# ---------------------------------------------------------------- pure logic

def build_queue(all_names: list[str], exclude: set[str], n: int = N_QUEUE) -> list[str]:
    """n frames outside `exclude`, spread evenly; the first half is evenly spread, the second fills the gaps."""
    cand = sorted(x for x in all_names if x not in exclude)
    if len(cand) <= n:
        return cand
    idx = list(dict.fromkeys(np.linspace(0, len(cand) - 1, n).round().astype(int).tolist()))
    order = idx[0::2] + idx[1::2]
    return [cand[i] for i in order]


def queue_for(vid: str, n: int = N_QUEUE) -> list[str]:
    names = [p.name for p in sorted(frames_dir(vid).glob("*.jpg"))]
    return build_queue(names, {p.name for p in pick_frames(vid)}, n)


def first_unlabeled(queue: list[str], labels: dict[str, FrameLabel]) -> int | None:
    for i, n in enumerate(queue):
        if n not in labels:
            return i
    return None


def mark(name: str, kind: str, point: Point | None = None) -> FrameLabel:
    """kind: 'visible' (needs point), 'none' or 'unsure'."""
    if kind == "visible":
        assert point is not None
        return FrameLabel(frame=name, puck_xy=point, puck_visible=True, goalie_labeled=False)
    return FrameLabel(frame=name, puck_visible=False, goalie_labeled=False, unsure=kind == "unsure")


def status(label: FrameLabel | None) -> str:
    if label is None:
        return "unlabeled"
    if label.unsure:
        return "unsure"
    return "visible" if label.puck_visible else "none"


def inset_origin(cursor: tuple[int, int], view_w: int, view_h: int, size: int, margin: int = MARGIN) -> tuple[int, int]:
    """Top-left of the magnifier: the corner away from the cursor (horizontally and vertically)."""
    x = view_w - size - margin if cursor[0] < view_w / 2 else margin
    y = view_h - size - margin if cursor[1] < view_h / 2 else margin
    return x, y


def crop_padded(img: np.ndarray, cx: int, cy: int, side: int) -> np.ndarray:
    """side x side crop centred on (cx, cy); outside the image is black."""
    out = np.zeros((side, side, *img.shape[2:]), dtype=img.dtype)
    x0, y0 = cx - side // 2, cy - side // 2
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + side, img.shape[1]), min(y0 + side, img.shape[0])
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


# ------------------------------------------------------------------ drawing

def draw_magnifier(view: np.ndarray, img: np.ndarray, cursor: tuple[int, int], scale: float) -> None:
    h, w = img.shape[:2]
    ox, oy = to_orig(*cursor, scale, w, h)
    size = REGION * ZOOM
    zoom = cv2.resize(crop_padded(img, ox, oy, REGION), (size, size), interpolation=cv2.INTER_NEAREST)
    c = size // 2
    cv2.line(zoom, (c, 0), (c, size - 1), (0, 255, 255), 1)
    cv2.line(zoom, (0, c), (size - 1, c), (0, 255, 255), 1)
    x0, y0 = inset_origin(cursor, view.shape[1], view.shape[0], size)
    view[y0:y0 + size, x0:x0 + size] = zoom
    cv2.rectangle(view, (x0, y0), (x0 + size, y0 + size), (255, 255, 255), 1)


def render(img: np.ndarray, label: FrameLabel | None, header: str, scale: float, cursor: tuple[int, int] | None):
    view = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if label is not None and label.puck_xy:
        c = (int(label.puck_xy[0] * scale), int(label.puck_xy[1] * scale))
        cv2.circle(view, c, 8, (0, 0, 255), 1)
    if cursor is not None:
        draw_magnifier(view, img, cursor, scale)
    overlay = view.copy()
    cv2.rectangle(overlay, (0, 0), (view.shape[1], 78), (0, 0, 0), -1)
    view = cv2.addWeighted(overlay, 0.55, view, 0.45, 0)
    for i, line in enumerate([header, *HELP]):
        cv2.putText(view, line, (8, 17 + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return view


# ----------------------------------------------------------------- UI loop

class Session:
    def __init__(self) -> None:
        self.scale = 1.0
        self.size = (1, 1)
        self.cursor: tuple[int, int] | None = None
        self.click: Point | None = None

    def on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        self.cursor = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.click = to_orig(x, y, self.scale, *self.size)


def label_video(vid: str, n: int) -> bool:
    """Label one video's queue. Returns False if the user quit."""
    queue = queue_for(vid, n)
    if not queue:
        print(f"{vid}: no frames found, skipping")
        return True
    labels = read_puck_file(vid)
    i = first_unlabeled(queue, labels)
    if i is None:
        print(f"{vid}: already labeled")
        return True
    sess = Session()
    cv2.setMouseCallback(WINDOW, sess.on_mouse)
    while 0 <= i < len(queue):
        name = queue[i]
        img = cv2.imread(str(frames_dir(vid) / name))
        if img is None:
            print(f"{vid}: cannot read {name}, skipping")
            i += 1
            continue
        h, w = img.shape[:2]
        sess.size, sess.scale, sess.click = (w, h), view_scale(w, h), None
        action = None
        while action is None:
            done = sum(q in labels for q in queue)
            header = f"{vid}  frame {i + 1}/{len(queue)}  {name}  [{status(labels.get(name))}]  labeled {done}/{len(queue)}"
            cv2.imshow(WINDOW, render(img, labels.get(name), header, sess.scale, sess.cursor))
            key = normalize_key(cv2.waitKeyEx(30))
            new = None
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                action = "quit"
            elif sess.click is not None:
                new, action, sess.click = mark(name, "visible", sess.click), "next", None
            elif key == "s":
                new, action = mark(name, "none"), "next"
            elif key == "u":
                new, action = mark(name, "unsure"), "next"
            elif key in ("b", "left"):
                action = "back"
            elif key in ("n", "right"):
                action = "next"
            elif key in ("q", "esc"):
                action = "quit"
            if new is not None:
                labels[name] = new
                write_puck_file(vid, labels)
        if action == "quit":
            return False
        i = max(i + (1 if action == "next" else -1), 0)
    print(f"{vid}: done ({sum(q in labels for q in queue)}/{len(queue)} labeled)")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Label the puck on extra frames per video.")
    ap.add_argument("ids", nargs="*", help="video ids (default: all in sources.csv, finished ones skipped)")
    ap.add_argument("--n", type=int, default=N_QUEUE, help="frames per video (default 60)")
    args = ap.parse_args()
    ids = [r["id"] for r in load_sources(args.ids)]
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        for vid in ids:
            if not label_video(vid, args.n):
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
