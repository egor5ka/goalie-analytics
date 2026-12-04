"""Shared paths and helpers for the footage scripts."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES_CSV = ROOT / "footage" / "sources.csv"
RAW_DIR = ROOT / "footage" / "raw"
CLIPS_DIR = ROOT / "footage" / "clips"
FRAMES_DIR = ROOT / "frames"
TAGS_DIR = ROOT / "tags"


def load_sources(ids: list[str] | None = None) -> list[dict[str, str]]:
    """Read sources.csv; if ids are given, keep only those rows (in csv order)."""
    with SOURCES_CSV.open(newline="", encoding="utf-8") as f:
        rows = [{k.strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]
    if ids:
        wanted = set(ids)
        unknown = wanted - {r["id"] for r in rows}
        if unknown:
            raise SystemExit(f"Unknown id(s): {', '.join(sorted(unknown))}")
        rows = [r for r in rows if r["id"] in wanted]
    return rows


def raw_path(vid: str) -> Path:
    return RAW_DIR / f"{vid}.mp4"


def clip_path(vid: str) -> Path:
    return CLIPS_DIR / f"{vid}_sample.mp4"


def frames_dir(vid: str) -> Path:
    return FRAMES_DIR / vid
