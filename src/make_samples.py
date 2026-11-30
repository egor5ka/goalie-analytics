"""Cut each sample window and extract frames.

Usage: python3 src/make_samples.py [--force] [id ...]

For every row in footage/sources.csv whose raw video exists:
  footage/raw/<id>.mp4 [sample_start, sample_end] -> footage/clips/<id>_sample.mp4
  one JPG every 2 s of the clip                   -> frames/<id>/<id>_00001.jpg ...
Existing clips/frames are reused unless --force is given (frames are rebuilt if the
clip is newer). Output is written to a temp name and moved into place only on success.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from common import CLIPS_DIR, ROOT, clip_path, frames_dir, load_sources, raw_path

FRAME_EVERY_S = 2
JPG_QUALITY = 2  # ffmpeg -q:v, 2 = high quality


def run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {r.stderr.strip().splitlines()[-3:]}")


def frames_stale(clip: Path, out_dir: Path) -> bool:
    """True if the frames folder is missing/empty or older than the clip."""
    if not out_dir.exists() or not any(out_dir.glob("*.jpg")):
        return True
    return clip.exists() and clip.stat().st_mtime > out_dir.stat().st_mtime


def cut_clip(vid: str, start: str, end: str, force: bool) -> None:
    out = clip_path(vid)
    if out.exists() and not force:
        print(f"{vid}: clip exists, reusing {out.relative_to(ROOT)}")
        return
    tmp = out.with_name(f"{vid}_sample.tmp.mp4")
    # Re-encode so the cut is frame-accurate (stream copy would snap to keyframes).
    run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", start, "-to", end, "-i", str(raw_path(vid)),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(tmp),
    ])
    os.replace(tmp, out)
    print(f"{vid}: clip {start}-{end} -> {out.relative_to(ROOT)}")


def extract_frames(vid: str, force: bool) -> int:
    out_dir = frames_dir(vid)
    if not force and not frames_stale(clip_path(vid), out_dir):
        n = len(list(out_dir.glob("*.jpg")))
        print(f"{vid}: {n} frames exist, reusing {out_dir.relative_to(ROOT)}")
        return n
    tmp_dir = out_dir.with_name(f"{vid}.tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(clip_path(vid)),
        "-vf", f"fps=1/{FRAME_EVERY_S}",
        "-q:v", str(JPG_QUALITY),
        str(tmp_dir / f"{vid}_%05d.jpg"),
    ])
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.replace(tmp_dir, out_dir)
    n = len(list(out_dir.glob("*.jpg")))
    print(f"{vid}: {n} frames -> {out_dir.relative_to(ROOT)}")
    return n


def main() -> int:
    args = sys.argv[1:]
    force = "--force" in args
    ids = [a for a in args if a != "--force"]
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for row in load_sources(ids):
        vid = row["id"]
        if not raw_path(vid).exists():
            print(f"{vid}: no raw video, skipping")
            failed.append(vid)
            continue
        try:
            cut_clip(vid, row["sample_start"], row["sample_end"], force)
            extract_frames(vid, force)
        except RuntimeError as e:
            print(f"{vid}: ERROR {e}")
            failed.append(vid)
    if failed:
        print(f"not processed: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
