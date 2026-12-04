"""Build the puck fine-tuning dataset in data/puck_ft/ (HockeyAI + our youth labels, 2 folds by game).

Layout:
  data/puck_ft/youth/<id>/{images,labels}/   symlinked labeled JPGs + YOLO labels (pseudo + our own)
  data/puck_ft/hockeyai/{images,labels}/     symlinks / copies of the HockeyAI frames
  data/puck_ft/<fold>/{train.txt,val.txt,data.yaml}

Fold A trains on youth v1 v3 v5 (tested on v2 v4); fold B trains on v2 v4 (tested on v1 v3 v5). HockeyAI
has no game ids, so it is training/validation data only. Existing youth labels are kept unless --force.
--tile also cuts 640x640 tiles from frames resized to 1280 px wide (data/puck_ft/tiles/, <fold>_tiles/) so
training can run at imgsz 640 with the puck at inference pixel scale; it replaces the non-tiled fold lists.

Usage: .venv/bin/python src/build_puck_dataset.py [--tile] [--force]
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

from common import ROOT, frames_dir

HAI_DIR = ROOT / "data" / "hockeyai" / "SHL"
OUT = ROOT / "data" / "puck_ft"
BASE = ROOT / "models" / "hockeyai" / "HockeyAI_model_weight.pt"
NAMES = ["centriod", "faceoff", "goal", "goalie", "player", "puck", "referee"]
GOALIE, PUCK = 3, 5
KEEP_PSEUDO = {0, 1, 2, 4, 6}
PSEUDO_CONF = 0.5
SIZE_CONF = 0.05
GOALIE_IOU = 0.3
DEFAULT_PUCK_WH = (0.0092, 0.013)
FOLDS = {"A": (["v1", "v3", "v5"], ["v2", "v4"]), "B": (["v2", "v4"], ["v1", "v3", "v5"])}
YOUTH_IDS = ["v1", "v2", "v3", "v4", "v5"]

Det = tuple[int, float, float, float, float, float]  # cls, x1, y1, x2, y2, conf


def yolo_line(cls: int, cx: float, cy: float, w: float, h: float, W: int, H: int) -> str:
    """YOLO label line from pixel centre and size."""
    return f"{cls} {cx / W:.6f} {cy / H:.6f} {w / W:.6f} {h / H:.6f}"


def box_line(cls: int, box: tuple[float, float, float, float], W: int, H: int) -> str:
    x1, y1, x2, y2 = box
    return yolo_line(cls, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, W, H)


def puck_line(click: tuple[float, float], dets: list[Det], W: int, H: int) -> str:
    """Class-5 line centred on our click; size from a nearby base-model puck detection, else the default."""
    r = max(10.0, 0.006 * W)
    best, best_d = None, r
    for cls, x1, y1, x2, y2, conf in dets:
        if cls != PUCK or conf < SIZE_CONF:
            continue
        d = ((x1 + x2) / 2 - click[0]) ** 2 + ((y1 + y2) / 2 - click[1]) ** 2
        if d ** 0.5 <= best_d:
            best, best_d = (x2 - x1, y2 - y1), d ** 0.5
    w, h = best if best else (DEFAULT_PUCK_WH[0] * W, DEFAULT_PUCK_WH[1] * H)
    return yolo_line(PUCK, click[0], click[1], w, h, W, H)


def pseudo_lines(dets: list[Det], goalie_box, W: int, H: int) -> list[str]:
    """Pseudo labels from base-model detections: no pucks; goalies only if not overlapping our goalie box."""
    from feas_common import iou

    out = []
    for cls, x1, y1, x2, y2, conf in dets:
        if conf < PSEUDO_CONF:
            continue
        if cls == GOALIE:
            if goalie_box is not None and iou((x1, y1, x2, y2), tuple(goalie_box)) >= GOALIE_IOU:
                continue
        elif cls not in KEEP_PSEUDO:
            continue
        out.append(box_line(cls, (x1, y1, x2, y2), W, H))
    return out


def frame_label_lines(label, dets: list[Det], W: int, H: int) -> list[str]:
    # Puck-only frames (goalie_labeled False) have no goalie box: the goalie is pseudo-labeled from the
    # base model (conf >= PSEUDO_CONF) like the other classes, with no overlap suppression.
    own_goalie = label.goalie_labeled and label.goalie_visible and label.goalie_box
    lines = pseudo_lines(dets, label.goalie_box if own_goalie else None, W, H)
    if own_goalie:
        lines.append(box_line(GOALIE, label.goalie_box, W, H))
    if label.puck_visible and label.puck_xy:
        lines.append(puck_line(label.puck_xy, dets, W, H))
    return lines


def repeat_list(paths: list[str], n: int) -> list[str]:
    return [p for _ in range(n) for p in paths]


def fold_train_list(pool_sample: list[str], youth: dict[str, list[str]], train_ids: list[str], repeat: int) -> list[str]:
    frames = [p for vid in train_ids for p in youth.get(vid, [])]
    return list(pool_sample) + repeat_list(frames, repeat)


def split_hockeyai(names: list[str], seed: int = 0, val_frac: float = 0.1) -> tuple[list[str], list[str]]:
    """(val, pool) from a fixed shuffle of sorted names."""
    names = sorted(names)
    random.Random(seed).shuffle(names)
    n_val = round(len(names) * val_frac)
    return sorted(names[:n_val]), sorted(names[n_val:])


TILE = 640
TILE_W = 1280
MARGIN = 32
MIN_AREA = 0.4

PxBox = tuple[int, float, float, float, float]  # cls, x1, y1, x2, y2 in resized pixels


def resized_size(W: int, H: int) -> tuple[int, int]:
    return TILE_W, max(TILE, round(H * TILE_W / W))


def parse_label_boxes(lines: list[str], W: int, H: int) -> list[PxBox]:
    """YOLO lines -> pixel boxes in the (W, H) frame (pass the resized size to apply the resize scale)."""
    out = []
    for ln in lines:
        c, cx, cy, w, h = ln.split()
        cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
        out.append((int(c), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return out


def random_tile(rng: random.Random, W: int, H: int) -> tuple[int, int]:
    return rng.randint(0, W - TILE), rng.randint(0, H - TILE)


def puck_tile(rng: random.Random, puck: PxBox, W: int, H: int) -> tuple[int, int]:
    """Random tile origin containing the whole puck box with >= MARGIN px (clamped at image borders)."""
    def pick(lo_box: float, hi_box: float, size: int) -> int:
        lo, hi = max(0, int(hi_box + MARGIN) + 1 - TILE), min(size - TILE, int(lo_box - MARGIN))
        if lo > hi:  # margin impossible near a border: stay inside the image
            lo = hi = min(max(0, round((lo_box + hi_box) / 2 - TILE / 2)), size - TILE)
        return rng.randint(lo, hi)
    return pick(puck[1], puck[3], W), pick(puck[2], puck[4], H)


def tile_lines(boxes: list[PxBox], x0: int, y0: int) -> list[str]:
    """Labels of the tile at (x0, y0): clip, drop boxes with < MIN_AREA of their area left (puck: centre outside)."""
    out = []
    for c, x1, y1, x2, y2 in boxes:
        nx1, ny1, nx2, ny2 = max(x1, x0), max(y1, y0), min(x2, x0 + TILE), min(y2, y0 + TILE)
        if nx2 <= nx1 or ny2 <= ny1:
            continue
        if c == PUCK:
            if not (x0 <= (x1 + x2) / 2 < x0 + TILE and y0 <= (y1 + y2) / 2 < y0 + TILE):
                continue
        elif (nx2 - nx1) * (ny2 - ny1) < MIN_AREA * (x2 - x1) * (y2 - y1):
            continue
        out.append(yolo_line(c, (nx1 + nx2) / 2 - x0, (ny1 + ny2) / 2 - y0, nx2 - nx1, ny2 - ny1, TILE, TILE))
    return out


def tile_origins(name: str, boxes: list[PxBox], W: int, H: int) -> list[tuple[int, int]]:
    """Two tile origins per frame: [puck tile (or random), random]; deterministic per frame name."""
    rng = random.Random(f"0:{name}")
    pucks = [b for b in boxes if b[0] == PUCK]
    first = puck_tile(rng, pucks[0], W, H) if pucks else random_tile(rng, W, H)
    return [first, random_tile(rng, W, H)]


def build_tiles(src_img: Path, src_lab: Path, out_dir: Path, force: bool) -> list[str]:
    """Write 2 tiles (+labels) for one frame under out_dir/{images,labels}; returns the tile image paths."""
    import cv2

    stem = src_img.stem
    img_dir, lab_dir = out_dir / "images", out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    paths = [img_dir / f"{stem}_t{k}.jpg" for k in range(2)]
    if not force and all(p.exists() and (lab_dir / f"{p.stem}.txt").exists() for p in paths):
        return [str(p) for p in paths]
    img = cv2.imread(str(src_img))
    H0, W0 = img.shape[:2]
    W, H = resized_size(W0, H0)
    if (W, H) != (W0, H0):
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    lines = src_lab.read_text(encoding="utf-8").splitlines() if src_lab.exists() else []
    boxes = parse_label_boxes([ln for ln in lines if ln.strip()], W, H)
    for k, (x0, y0) in enumerate(tile_origins(stem, boxes, W, H)):
        cv2.imwrite(str(paths[k]), img[y0:y0 + TILE, x0:x0 + TILE], [cv2.IMWRITE_JPEG_QUALITY, 95])
        (lab_dir / f"{paths[k].stem}.txt").write_text("\n".join(tile_lines(boxes, x0, y0)) + "\n", encoding="utf-8")
    return [str(p) for p in paths]


def tiles_for(paths: list[str], out_dir: Path, force: bool) -> list[str]:
    out = []
    for p in paths:
        src = Path(p)
        out += build_tiles(src, Path(p.replace("/images/", "/labels/")).with_suffix(".txt"), out_dir, force)
    return out


def link(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src)


def build_youth(vid: str, force: bool, model) -> list[str]:
    """Build one game's images/labels; returns absolute (unresolved) image paths."""
    import cv2

    from feas_common import read_puck_labels

    labels = read_puck_labels(vid)
    img_dir, lab_dir = OUT / "youth" / vid / "images", OUT / "youth" / vid / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in sorted(labels):
        src = frames_dir(vid) / name
        if not src.exists():
            continue
        link(src, img_dir / name)
        paths.append(str(img_dir / name))
        lab_file = lab_dir / (Path(name).stem + ".txt")
        if lab_file.exists() and not force:
            continue
        img = cv2.imread(str(src))
        H, W = img.shape[:2]
        res = model.predict(img, conf=SIZE_CONF, imgsz=1280, verbose=False)[0]
        dets = [(int(c), *[float(v) for v in xy], float(cf)) for xy, cf, c in
                zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy())]
        lab_file.write_text("\n".join(frame_label_lines(labels[name], dets, W, H)) + "\n", encoding="utf-8")
    return paths


def build_hockeyai(force: bool) -> tuple[list[str], list[str]]:
    img_dir, lab_dir = OUT / "hockeyai" / "images", OUT / "hockeyai" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in (HAI_DIR / "frames").glob("*.jpg"))
    for n in names:
        if force or not (img_dir / f"{n}.jpg").is_symlink():
            link(HAI_DIR / "frames" / f"{n}.jpg", img_dir / f"{n}.jpg")
        if force or not (lab_dir / f"{n}.txt").exists():
            shutil.copyfile(HAI_DIR / "annotations" / f"{n}.txt", lab_dir / f"{n}.txt")
    val, pool = split_hockeyai(names)
    to_path = lambda ns: [str(img_dir / f"{n}.jpg") for n in ns]
    return to_path(val), to_path(pool)


def count_labels(img_paths: list[str]) -> tuple[int, int, int]:
    """(images, puck lines, goalie lines) from the label files next to the images."""
    pk = gl = 0
    for p in img_paths:
        lf = Path(p.replace("/images/", "/labels/")).with_suffix(".txt")
        for line in lf.read_text(encoding="utf-8").splitlines():
            c = line.split()[:1]
            pk += c == [str(PUCK)]
            gl += c == [str(GOALIE)]
    return len(img_paths), pk, gl


def write_fold(fold: str, train: list[str], val: list[str]) -> Path:
    d = OUT / fold
    d.mkdir(parents=True, exist_ok=True)
    (d / "train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (d / "val.txt").write_text("\n".join(val) + "\n", encoding="utf-8")
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    (d / "data.yaml").write_text(f"train: {d / 'train.txt'}\nval: {d / 'val.txt'}\nnames:\n{names}\n", encoding="utf-8")
    return d


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--youth-repeat", type=int, default=4)
    ap.add_argument("--hockeyai-sample", type=int, default=600, help="HockeyAI pool frames per fold")
    ap.add_argument("--tile", action="store_true", help="build 640x640 tiles and <fold>_tiles lists instead of full frames")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    model = None
    youth: dict[str, list[str]] = {}
    for vid in YOUTH_IDS:
        if model is None and (a.force or not (OUT / "youth" / vid / "labels").exists()
                              or not any((OUT / "youth" / vid / "labels").glob("*.txt"))):
            from ultralytics import YOLO

            model = YOLO(str(BASE))
        youth[vid] = build_youth(vid, a.force, model)
    val, pool = build_hockeyai(a.force)
    sample = sorted(random.Random(0).sample(pool, min(a.hockeyai_sample, len(pool))))
    print(f"HockeyAI: {len(val)} val, {len(pool)} pool, {len(sample)} sampled per fold")
    for vid in YOUTH_IDS:
        n, pk, gl = count_labels(youth[vid])
        print(f"  {vid}: {n} frames, {pk} puck, {gl} goalie labels")
    suffix = ""
    if a.tile:
        suffix = "_tiles"
        troot = OUT / "tiles"
        youth = {v: tiles_for(ps, troot / v, a.force) for v, ps in youth.items()}
        sample = tiles_for(sample, troot / "hockeyai", a.force)
        val = tiles_for(val, troot / "hockeyai_val", a.force)
        for vid in YOUTH_IDS:
            n, pk, gl = count_labels(youth[vid])
            print(f"  tiles {vid}: {n} tiles, {pk} puck, {gl} goalie labels")
    for fold, (train_ids, test_ids) in FOLDS.items():
        train = fold_train_list(sample, youth, train_ids, a.youth_repeat)
        write_fold(fold + suffix, train, val)
        n, pk, gl = count_labels(train)
        print(f"fold {fold}{suffix}: train {'+'.join(train_ids)} (test {'+'.join(test_ids)}): "
              f"{n} images, {pk} puck, {gl} goalie labels; val {len(val)} HockeyAI")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
