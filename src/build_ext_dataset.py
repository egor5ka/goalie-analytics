"""Build the external Roboflow puck sets into one YOLO training list (runs on the GPU PC).

Build mode extracts rf_puck-detection-wmxyl, rf_puck-detection-4 (one copy per base name, 2000 sampled) and
rf_goalie-cam-puck to <out>/<name>/images|labels, maps every human box to class 5 (puck), adds base-model
pseudo labels for the other classes, and writes <out>/ext_train.txt and ext_val.txt (absolute paths).
Merge mode appends ext_train to <bundle>/data/{A,B}_train.txt and replaces {A,B}_val.txt with ext_val;
pristine copies are kept as *.orig, so it is idempotent. The script is self-contained because the PC has
no repo, so its constants mirror build_puck_dataset.py.

Usage:
  python build_ext_dataset.py [--ext ~/goalie_data/ext] [--out ~/goalie_data/ext_built]
                              [--weights ~/goalie_data/base.pt] [--n-puck4 2000] [--device 0]
  python build_ext_dataset.py --merge-into ~/goalie_train [--out ~/goalie_data/ext_built]
"""
from __future__ import annotations

import argparse
import io
import random
import re
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

PUCK = 5
KEEP_PSEUDO = {0, 1, 2, 3, 4, 6}  # build_puck_dataset.KEEP_PSEUDO plus goalie (no human goalie box here)
PSEUDO_CONF = 0.5
PUCK4_SIZE = (1280, 720)
MEMBER_RE = re.compile(r"^(train|valid|test)/(images|labels)/([^/]+)$")
IMG_EXT = {".jpg", ".jpeg", ".png"}
SOURCES = {  # name -> (zip dir, {split: TRAIN/VAL})
    "wmxyl": ("rf_puck-detection-wmxyl", {"train": "train", "test": "train", "valid": "val"}),
    "puck4": ("rf_puck-detection-4", {"train": "train"}),
    "goaliecam": ("rf_goalie-cam-puck", {"train": "train", "valid": "train", "test": "train"}),
}


def safe_member(name: str) -> bool:
    """True if a zip member path is relative and has no '..' component."""
    if not name or name.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", name):
        return False
    return ".." not in PurePosixPath(name.replace("\\", "/")).parts


def index_zip(zf: zipfile.ZipFile) -> dict[str, dict[str, dict[str, str]]]:
    """{split: {stem: {'img': member, 'lbl': member}}}; raises ValueError on an unsafe member path."""
    out: dict[str, dict[str, dict[str, str]]] = {}
    for name in zf.namelist():
        if not safe_member(name):
            raise ValueError(f"unsafe zip member: {name!r}")
        m = MEMBER_RE.match(name)
        if not m:
            continue
        split, kind, fname = m.groups()
        p = PurePosixPath(fname)
        if kind == "images" and p.suffix.lower() not in IMG_EXT:
            continue
        if kind == "labels" and p.suffix.lower() != ".txt":
            continue
        out.setdefault(split, {}).setdefault(p.stem, {})["img" if kind == "images" else "lbl"] = name
    for split in out:  # drop label files without an image
        out[split] = {s: v for s, v in out[split].items() if "img" in v}
    return out


def base_name(stem: str) -> str:
    """Roboflow '<base>.rf.<hash>' -> '<base>' (names without the suffix are returned unchanged)."""
    return re.sub(r"\.rf\.[0-9A-Za-z]+$", "", stem)


def pick_one_per_base(stems: list[str]) -> dict[str, str]:
    """{base: lexicographically first stem}."""
    best: dict[str, str] = {}
    for s in sorted(stems):
        best.setdefault(base_name(s), s)
    return best


def choose_puck4(train_stems: list[str], skip_bases: set[str], n: int, seed: int = 0) -> list[str]:
    """Deterministic: one copy per base, drop bases in skip_bases, sample n bases (sorted, seeded)."""
    per_base = pick_one_per_base(train_stems)
    bases = sorted(b for b in per_base if b not in skip_bases)
    chosen = sorted(random.Random(seed).sample(bases, min(n, len(bases))))
    return [per_base[b] for b in chosen]


def remap_label_text(text: str) -> tuple[list[str], int]:
    """Every human box -> class 5. Polygons become their bounding box. Returns (lines, n_bad_lines)."""
    lines, bad = [], 0
    for raw in text.splitlines():
        t = raw.split()
        if not t:
            continue
        try:
            v = [float(x) for x in t[1:]]
            if len(v) == 4:
                cx, cy, w, h = v
            elif len(v) >= 6 and len(v) % 2 == 0:
                xs, ys = v[0::2], v[1::2]
                cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                w, h = max(xs) - min(xs), max(ys) - min(ys)
            else:
                raise ValueError
        except ValueError:
            bad += 1
            continue
        lines.append(f"{PUCK} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines, bad


def resize_jpeg(data: bytes, size: tuple[int, int]) -> bytes:
    from PIL import Image

    im = Image.open(io.BytesIO(data)).convert("RGB").resize(size, Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=95)
    return buf.getvalue()


def _to_list(x) -> list:
    return x.tolist() if hasattr(x, "tolist") else list(x)


def result_lines(cls, conf, xyxyn) -> list[str]:
    """YOLO lines for confident detections of KEEP_PSEUDO classes (never puck), clipped to the image."""
    out = []
    for c, p, (x1, y1, x2, y2) in zip(_to_list(cls), _to_list(conf), _to_list(xyxyn)):
        c = int(c)
        if p < PSEUDO_CONF or c not in KEEP_PSEUDO:
            continue
        x1, y1, x2, y2 = (min(1.0, max(0.0, v)) for v in (x1, y1, x2, y2))
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            continue
        out.append(f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
    return out


def add_pseudo(model, img_paths: list[Path], batch: int = 16, device="0", imgsz: int = 1280) -> Counter:
    """Append base-model pseudo boxes to each image's label file (images/ -> labels/). Returns per-class counts."""
    counts: Counter = Counter()
    for i in range(0, len(img_paths), batch):
        chunk = img_paths[i:i + batch]
        results = model([str(p) for p in chunk], imgsz=imgsz, conf=PSEUDO_CONF, device=device, half=True,
                        verbose=False)
        for p, r in zip(chunk, results):
            lines = result_lines(r.boxes.cls, r.boxes.conf, r.boxes.xyxyn)
            if not lines:
                continue
            lbl = p.parent.parent / "labels" / (p.stem + ".txt")
            old = lbl.read_text() if lbl.exists() else ""
            if old and not old.endswith("\n"):
                old += "\n"
            lbl.write_text(old + "\n".join(lines) + "\n")
            counts.update(int(l.split()[0]) for l in lines)
    return counts


def extract(zf, idx, name: str, stems_by_split: dict[str, list[str]], out_dir: Path,
            resize: tuple[int, int] | None = None) -> list[tuple[Path, str, int, int]]:
    """Write chosen images and remapped labels. Returns [(image path, 'train'|'val', puck boxes, ...)]."""
    split_to_set = SOURCES[name][1]
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    done = []
    for split, stems in stems_by_split.items():
        for stem in stems:
            ent = idx[split][stem]
            ext = PurePosixPath(ent["img"]).suffix.lower()
            data = zf.read(ent["img"])
            if resize:
                data, ext = resize_jpeg(data, resize), ".jpg"
            fname = f"{name}_{stem}"
            img_path = out_dir / "images" / (fname + ext)
            img_path.write_bytes(data)
            text = zf.read(ent["lbl"]).decode("utf-8", "replace") if "lbl" in ent else ""
            lines, _ = remap_label_text(text)
            (out_dir / "labels" / (fname + ".txt")).write_text("".join(l + "\n" for l in lines))
            done.append((img_path, split_to_set[split], len(lines), 0))
    return done


def build(ext: Path, out: Path, weights: Path | None, n_puck4: int, device: str, batch: int) -> dict:
    t0 = time.time()
    stats = {"images": Counter(), "puck_boxes": Counter(), "empty": Counter(), "pseudo": Counter()}
    train, val = [], []
    zips = {}
    for name, (folder, _) in SOURCES.items():
        zips[name] = zipfile.ZipFile(ext / folder / "export.zip")
    idx = {n: index_zip(z) for n, z in zips.items()}

    wm_bases = {base_name(s) for sp in idx["wmxyl"].values() for s in sp}
    plans = {
        "wmxyl": {sp: sorted(st) for sp, st in idx["wmxyl"].items() if sp in SOURCES["wmxyl"][1]},
        "puck4": {"train": choose_puck4(list(idx["puck4"].get("train", {})), wm_bases, n_puck4)},
        "goaliecam": {sp: sorted(st) for sp, st in idx["goaliecam"].items() if sp in SOURCES["goaliecam"][1]},
    }
    all_imgs: list[Path] = []
    for name, plan in plans.items():
        resize = PUCK4_SIZE if name == "puck4" else None
        for img, which, n_puck, _ in extract(zips[name], idx[name], name, plan, out / name, resize):
            (val if which == "val" else train).append(img)
            key = f"{name}/{which}"
            stats["images"][key] += 1
            stats["puck_boxes"][key] += n_puck
            stats["empty"][key] += n_puck == 0
            all_imgs.append(img)
    for z in zips.values():
        z.close()

    if weights is not None:
        from ultralytics import YOLO

        stats["pseudo"] = add_pseudo(YOLO(str(weights)), all_imgs, batch=batch, device=device)
    (out / "ext_train.txt").write_text("".join(f"{p}\n" for p in train))
    (out / "ext_val.txt").write_text("".join(f"{p}\n" for p in val))
    stats["seconds"] = time.time() - t0
    return stats


def merge_into(bundle: Path, out: Path) -> dict[str, int]:
    """Append ext_train to {A,B}_train and replace {A,B}_val with ext_val; rebuilt from *.orig each time."""
    ext_train = (out / "ext_train.txt").read_text().splitlines()
    ext_val = (out / "ext_val.txt").read_text().splitlines()
    counts = {}
    for fold in "AB":
        for kind in ("train", "val"):
            f = bundle / "data" / f"{fold}_{kind}.txt"
            orig = f.with_name(f.name + ".orig")
            if not orig.exists():
                shutil.copyfile(f, orig)
            lines = orig.read_text().splitlines()
            lines = lines + ext_train if kind == "train" else ext_val
            f.write_text("".join(l + "\n" for l in lines))
            counts[f.name] = len(lines)
    return counts


def print_summary(stats: dict) -> None:
    print("images per source/split:", dict(sorted(stats["images"].items())))
    print("puck boxes:", dict(sorted(stats["puck_boxes"].items())), "total", sum(stats["puck_boxes"].values()))
    print("empty (no human puck):", dict(sorted(stats["empty"].items())), "total", sum(stats["empty"].values()))
    print("pseudo boxes per class:", dict(sorted(stats["pseudo"].items())))
    print(f"time {stats['seconds'] / 60:.1f} min")


def main(argv: list[str]) -> int:
    home = Path.home() / "goalie_data"
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", type=Path, default=home / "ext")
    ap.add_argument("--out", type=Path, default=home / "ext_built")
    ap.add_argument("--weights", type=Path, default=home / "base.pt")
    ap.add_argument("--n-puck4", type=int, default=2000)
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--no-pseudo", action="store_true")
    ap.add_argument("--merge-into", type=Path)
    a = ap.parse_args(argv)
    if a.merge_into:
        for k, v in merge_into(a.merge_into.expanduser(), a.out).items():
            print(k, v)
        return 0
    print_summary(build(a.ext, a.out, None if a.no_pseudo else a.weights, a.n_puck4, a.device, a.batch))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
