"""Hand-label goalie ground truth on 30 frames per video (feasibility study).

Usage: .venv/bin/python src/feas_label.py [--redo] [v3 v4 ...]
"""

from __future__ import annotations

import argparse
import dataclasses
import sys

import cv2

from common import load_sources
from feas_common import Box, FrameLabel, N_LABEL_FRAMES, Point, pick_frames, read_labels, write_labels

WINDOW = "feas_label"
MAX_W, MAX_H = 1600, 900
MIN_DRAG = 4  # view pixels; smaller drags are treated as clicks

HELP = [
    "drag: goalie box | P+click: puck | X: clear puck | R: number readable",
    "S: goalie not in frame | N/Right: next | B/Left: back | Q/Esc: quit",
]

# waitKeyEx codes for arrows (macOS/Windows, Linux/GTK).
LEFT_KEYS = {2424832, 65361, 63234}
RIGHT_KEYS = {2555904, 65363, 63235}
ESC = 27


# ---------------------------------------------------------------- pure logic

def normalize_key(code: int) -> str:
    """Map a waitKeyEx code to 'left', 'right', 'esc' or a lowercase character ('' if none)."""
    if code in LEFT_KEYS:
        return "left"
    if code in RIGHT_KEYS:
        return "right"
    if code == ESC:
        return "esc"
    if 0 < code < 256:
        return chr(code).lower()
    return ""


def apply_key(label: FrameLabel, key: str, puck_mode: bool) -> tuple[FrameLabel, bool, str | None]:
    """Key -> (new label, new puck_mode, action). Action is 'next', 'back', 'quit' or None."""
    if key in ("n", "right"):
        return label, False, "next"
    if key in ("b", "left"):
        return label, False, "back"
    if key in ("q", "esc"):
        return label, False, "quit"
    if key == "p":
        return label, not puck_mode, None
    if key == "x":
        return dataclasses.replace(label, puck_xy=None, puck_visible=False), False, None
    if key == "r":
        return dataclasses.replace(label, number_readable=not label.number_readable), puck_mode, None
    if key == "s":
        if label.goalie_visible:
            return dataclasses.replace(
                label, goalie_visible=False, goalie_box=None, number_readable=False), puck_mode, None
        return dataclasses.replace(label, goalie_visible=True), puck_mode, None
    return label, puck_mode, None


def is_complete(label: FrameLabel) -> bool:
    """A frame may be saved only if the goalie is marked absent or has a box."""
    return (not label.goalie_visible) or label.goalie_box is not None


def set_box(label: FrameLabel, box: Box) -> FrameLabel:
    return dataclasses.replace(label, goalie_box=box, goalie_visible=True)


def set_puck(label: FrameLabel, point: Point) -> FrameLabel:
    return dataclasses.replace(label, puck_xy=point, puck_visible=True)


def view_scale(w: int, h: int) -> float:
    return min(MAX_W / w, MAX_H / h)


def to_orig(x: float, y: float, scale: float, w: int, h: int) -> Point:
    """View coordinates -> original pixels, clamped to the image."""
    return (min(max(int(round(x / scale)), 0), w - 1), min(max(int(round(y / scale)), 0), h - 1))


def drag_to_box(p0: tuple[int, int], p1: tuple[int, int], scale: float, w: int, h: int) -> Box | None:
    """Two view points -> normalized original-pixel box, or None if the drag was too small."""
    if abs(p1[0] - p0[0]) < MIN_DRAG or abs(p1[1] - p0[1]) < MIN_DRAG:
        return None
    a = to_orig(*p0, scale, w, h)
    b = to_orig(*p1, scale, w, h)
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))


def first_unlabeled(names: list[str], labels: dict[str, FrameLabel]) -> int | None:
    for i, n in enumerate(names):
        if n not in labels:
            return i
    return None


# ------------------------------------------------------------------ drawing

def state_text(label: FrameLabel, puck_mode: bool) -> str:
    box = " ".join(map(str, label.goalie_box)) if label.goalie_box else "-"
    puck = " ".join(map(str, label.puck_xy)) if label.puck_xy else "-"
    text = (f"goalie={int(label.goalie_visible)} box={box} number={int(label.number_readable)} "
            f"puck={int(label.puck_visible)} xy={puck}")
    return text + "  [PUCK MODE: click]" if puck_mode else text


def render(img, label: FrameLabel, header: str, puck_mode: bool, scale: float, drag=None,
           warn: bool = False):
    view = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if label.goalie_box:
        x1, y1, x2, y2 = (int(v * scale) for v in label.goalie_box)
        cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 2)
    if drag:
        cv2.rectangle(view, drag[0], drag[1], (0, 255, 255), 1)
    if label.puck_xy:
        c = (int(label.puck_xy[0] * scale), int(label.puck_xy[1] * scale))
        cv2.circle(view, c, 6, (0, 0, 255), 2)
        cv2.drawMarker(view, c, (0, 0, 255), cv2.MARKER_CROSS, 16, 1)
    strip_h = 96 if warn else 78
    overlay = view.copy()
    cv2.rectangle(overlay, (0, 0), (view.shape[1], strip_h), (0, 0, 0), -1)
    view = cv2.addWeighted(overlay, 0.55, view, 0.45, 0)
    lines = [header, state_text(label, puck_mode), *HELP]
    for i, line in enumerate(lines):
        cv2.putText(view, line, (8, 17 + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if warn:
        cv2.putText(view, "draw the goalie box or press S", (8, 17 + len(lines) * 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return view


# ----------------------------------------------------------------- UI loop

class Session:
    """Mouse/drag state for the current frame."""

    def __init__(self) -> None:
        self.label: FrameLabel | None = None
        self.puck_mode = False
        self.scale = 1.0
        self.size = (1, 1)  # (w, h) of the original image
        self.start: tuple[int, int] | None = None
        self.cur: tuple[int, int] | None = None

    def on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        if self.label is None:
            return
        w, h = self.size
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.puck_mode:
                self.label = set_puck(self.label, to_orig(x, y, self.scale, w, h))
                self.puck_mode = False
            else:
                self.start = self.cur = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.start:
            self.cur = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.start:
            box = drag_to_box(self.start, (x, y), self.scale, w, h)
            if box:
                self.label = set_box(self.label, box)
            self.start = self.cur = None


def label_video(vid: str, redo: bool) -> bool:
    """Label one video. Returns False if the user quit."""
    paths = pick_frames(vid)
    if not paths:
        print(f"{vid}: no frames found, skipping")
        return True
    names = [p.name for p in paths]
    labels = read_labels(vid)
    start = 0 if redo else first_unlabeled(names, labels)
    if start is None:
        print(f"{vid}: already labeled (use --redo to redo)")
        return True

    sess = Session()
    cv2.setMouseCallback(WINDOW, sess.on_mouse)
    i = start
    while 0 <= i < len(paths):
        img = cv2.imread(str(paths[i]))
        if img is None:
            print(f"{vid}: cannot read {paths[i].name}, skipping")
            i += 1
            continue
        h, w = img.shape[:2]
        sess.size, sess.scale = (w, h), view_scale(w, h)
        sess.label = labels.get(names[i]) or FrameLabel(frame=names[i])
        sess.puck_mode, sess.start, sess.cur = False, None, None
        header = f"{vid} {i + 1}/{len(paths)}"
        action = None
        warn = False
        while action is None:
            drag = (sess.start, sess.cur) if sess.start and sess.cur else None
            warn = warn and not is_complete(sess.label)
            cv2.imshow(WINDOW, render(img, sess.label, header, sess.puck_mode, sess.scale, drag, warn))
            code = cv2.waitKeyEx(30)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                action = "quit"
            elif code != -1:
                sess.label, sess.puck_mode, action = apply_key(sess.label, normalize_key(code), sess.puck_mode)
                if action in ("next", "back") and not is_complete(sess.label):
                    action, warn = None, True
        if is_complete(sess.label):
            labels[names[i]] = sess.label
            write_labels(vid, labels)
        if action == "quit":
            return False
        i += 1 if action == "next" else -1
        i = max(i, 0)
    print(f"{vid}: done ({len(labels)}/{N_LABEL_FRAMES} frames labeled)")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Label goalie ground truth on 30 frames per video.")
    ap.add_argument("ids", nargs="*", help="video ids (default: all in sources.csv)")
    ap.add_argument("--redo", action="store_true", help="re-label videos that are already complete")
    args = ap.parse_args()
    ids = [r["id"] for r in load_sources(args.ids)]
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        for vid in ids:
            if not label_video(vid, args.redo):
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
