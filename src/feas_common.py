"""Shared helpers for the goalie feasibility study: frame picking, label CSV, IoU."""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common import TAGS_DIR, frames_dir

N_LABEL_FRAMES = 30
COLUMNS = ["frame", "goalie_box", "goalie_visible", "number_readable", "puck_xy", "puck_visible"]

Box = tuple[int, int, int, int]
Point = tuple[int, int]


@dataclass
class FrameLabel:
    """Ground truth for one frame; coordinates are in original image pixels."""

    frame: str
    goalie_box: Box | None = None
    goalie_visible: bool = True
    number_readable: bool = False
    puck_xy: Point | None = None
    puck_visible: bool = False
    goalie_labeled: bool = True  # False for puck-only frames: goalie unknown, not "absent"
    unsure: bool = False  # puck-only frames: occluded / can't tell (dropped by read_puck_labels)


def pick_frames(vid: str) -> list[Path]:
    """N_LABEL_FRAMES frames spread evenly over the sorted frames of a video."""
    files = sorted(frames_dir(vid).glob("*.jpg"))
    if not files:
        return []
    idx = np.linspace(0, len(files) - 1, N_LABEL_FRAMES).round().astype(int)
    return [files[i] for i in dict.fromkeys(idx.tolist())]


def labels_path(vid: str) -> Path:
    return TAGS_DIR / f"feasibility_{vid}.csv"


def _ints(text: str, n: int) -> tuple[int, ...] | None:
    parts = (text or "").split()
    if len(parts) != n:
        return None
    return tuple(int(float(p)) for p in parts)


def _flag(text: str) -> bool:
    return (text or "").strip() == "1"


def read_labels(vid: str, path: Path | None = None) -> dict[str, FrameLabel]:
    path = path or labels_path(vid)
    if not path.exists():
        return {}
    labels: dict[str, FrameLabel] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = (row.get("frame") or "").strip()
            if not name:
                continue
            labels[name] = FrameLabel(
                frame=name,
                goalie_box=_ints(row.get("goalie_box", ""), 4),  # type: ignore[arg-type]
                goalie_visible=_flag(row.get("goalie_visible", "")),
                number_readable=_flag(row.get("number_readable", "")),
                puck_xy=_ints(row.get("puck_xy", ""), 2),  # type: ignore[arg-type]
                puck_visible=_flag(row.get("puck_visible", "")),
            )
    return labels


def write_labels(vid: str, labels: dict[str, FrameLabel], path: Path | None = None) -> None:
    """Write all labels in frame order, atomically (temp file + os.replace)."""
    path = path or labels_path(vid)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for name in sorted(labels):
            lab = labels[name]
            w.writerow([
                name,
                " ".join(str(int(v)) for v in lab.goalie_box) if lab.goalie_box else "",
                int(lab.goalie_visible),
                int(lab.number_readable),
                " ".join(str(int(v)) for v in lab.puck_xy) if lab.puck_xy else "",
                int(lab.puck_visible),
            ])
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


PUCK_COLUMNS = ["frame", "puck_xy", "puck_visible", "unsure"]


def puck_labels_path(vid: str) -> Path:
    return TAGS_DIR / f"puck_{vid}.csv"


def read_puck_file(vid: str, path: Path | None = None) -> dict[str, FrameLabel]:
    """Puck-only labels (tags/puck_<id>.csv), including unsure frames."""
    path = path or puck_labels_path(vid)
    if not path.exists():
        return {}
    labels: dict[str, FrameLabel] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = (row.get("frame") or "").strip()
            if not name:
                continue
            labels[name] = FrameLabel(
                frame=name,
                puck_xy=_ints(row.get("puck_xy", ""), 2),  # type: ignore[arg-type]
                puck_visible=_flag(row.get("puck_visible", "")),
                goalie_labeled=False,
                unsure=_flag(row.get("unsure", "")),
            )
    return labels


def write_puck_file(vid: str, labels: dict[str, FrameLabel], path: Path | None = None) -> None:
    """Write puck-only labels in frame order, atomically."""
    path = path or puck_labels_path(vid)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(PUCK_COLUMNS)
        for name in sorted(labels):
            lab = labels[name]
            w.writerow([name, " ".join(str(int(v)) for v in lab.puck_xy) if lab.puck_xy else "",
                        int(lab.puck_visible), int(lab.unsure)])
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_puck_labels(vid: str, feas_path: Path | None = None, puck_path: Path | None = None) -> dict[str, FrameLabel]:
    """feasibility_<id>.csv plus puck_<id>.csv; the feasibility label wins, unsure puck frames are dropped."""
    merged = {n: l for n, l in read_puck_file(vid, puck_path).items() if not l.unsure}
    merged.update(read_labels(vid, feas_path))
    return merged


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes; 0.0 if degenerate."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0, iw) * max(0, ih)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
