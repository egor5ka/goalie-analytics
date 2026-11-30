"""Print a probe table for every video in footage/sources.csv.

Usage: python3 src/probe.py [id ...]

Columns: resolution, fps, duration and file size of the raw video and of the
sample clip, plus the number of extracted sample frames.
"""

from __future__ import annotations

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from common import clip_path, frames_dir, load_sources, raw_path


def parse_fps(stream: dict) -> float:
    """First non-zero of avg_frame_rate, r_frame_rate (e.g. "30000/1001"); else 0.0."""
    for key in ("avg_frame_rate", "r_frame_rate"):
        try:
            fps = float(Fraction(stream.get(key) or "0/0"))
        except (ValueError, ZeroDivisionError, TypeError):
            continue
        if fps > 0:
            return fps
    return 0.0


def ffprobe(path: Path) -> dict | None:
    if not path.exists():
        return None
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", "-select_streams", "v:0", str(path)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        return None
    data = json.loads(r.stdout)
    stream = (data.get("streams") or [{}])[0]
    fmt = data.get("format", {})
    return {
        "res": f"{stream.get('width', '?')}x{stream.get('height', '?')}",
        "fps": parse_fps(stream),
        "dur": float(fmt.get("duration") or 0),
        "size": path.stat().st_size,
        "codec": stream.get("codec_name", "?"),
    }


def hms(sec: float) -> str:
    s = int(round(sec))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def mb(n: int) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def main() -> int:
    header = ["id", "format", "resolution", "fps", "codec", "duration", "size",
              "sample dur", "sample size", "frames"]
    rows = []
    for src in load_sources(sys.argv[1:]):
        vid = src["id"]
        raw, clip = ffprobe(raw_path(vid)), ffprobe(clip_path(vid))
        fdir = frames_dir(vid)
        n_frames = len(list(fdir.glob("*.jpg"))) if fdir.exists() else 0
        rows.append([
            vid, src["format"],
            raw["res"] if raw else "missing",
            f"{raw['fps']:.2f}" if raw else "-",
            raw["codec"] if raw else "-",
            hms(raw["dur"]) if raw else "-",
            mb(raw["size"]) if raw else "-",
            hms(clip["dur"]) if clip else "-",
            mb(clip["size"]) if clip else "-",
            str(n_frames),
        ])
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    line = lambda cells: "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"
    print(line(header))
    print("|" + "|".join("-" * (w + 2) for w in widths) + "|")
    for r in rows:
        print(line(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
