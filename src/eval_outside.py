"""Test puck detectors on an outside labeled set (Roboflow ice-metrica export; runs on the GPU PC).

Extracts one image per Roboflow base name (puck boxes only; no-puck images stay as negatives), drops images
within Hamming distance <= 4 (64-bit dHash) of any training image, then scores each weights file.
A prediction matches a GT puck if the centre distance is <= max(8 px, 1.5 * GT box diagonal).

Usage: python eval_outside.py --weights base=~/goalie_data/base.pt extA=~/goalie_eval/models/ext/puck_ft_A.pt
           [--zip ~/goalie_data/ext/rf_ice-metrica/export.zip] [--out ~/goalie_data/outside_test]
           [--train-dirs ~/goalie_data/ext_built] [--imgsz 1280] [--batch 16] [--device 0]
           [--report ~/goalie_eval/reports/outside_test.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ext_dataset import IMG_EXT, MEMBER_RE, base_name, pick_one_per_base, safe_member  # noqa: E402

HAMMING_MAX = 4
MIN_DIST_PX = 8.0
DIAG_FACTOR = 1.5
PRED_CONF = 0.05
THRESHOLDS = (0.25, 0.5)
Box = tuple[float, float, float, float]  # cx, cy, w, h (pixels)
Pred = tuple[float, float, float]  # conf, cx, cy


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval (lo, hi) for k successes out of n (same as puck_track.wilson)."""
    if n == 0:
        return 0.0, 1.0
    ph = k / n
    d = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / d
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def class_index(names, wanted: str) -> int:
    """Index of the class called `wanted` (case-insensitive) in a data.yaml/model names list or dict."""
    items = names.items() if isinstance(names, dict) else enumerate(names)
    for i, n in items:
        if str(n).lower() == wanted.lower():
            return int(i)
    raise ValueError(f"class {wanted!r} not in names")


def select_members(names: list[str]) -> dict[str, dict[str, str]]:
    """{base: {'split','stem','img','lbl'?}} one image per base over all splits (test, valid, train preference).
    Raises ValueError on an unsafe member path."""
    found: dict[str, dict[str, dict[str, str]]] = {}
    for name in names:
        if not safe_member(name):
            raise ValueError(f"unsafe zip member: {name!r}")
        m = MEMBER_RE.match(name)
        if not m:
            continue
        split, kind, fname = m.groups()
        p = PurePosixPath(fname)
        if kind == "images" and p.suffix.lower() in IMG_EXT:
            found.setdefault(split, {}).setdefault(p.stem, {})["img"] = name
        elif kind == "labels" and p.suffix.lower() == ".txt":
            found.setdefault(split, {}).setdefault(p.stem, {})["lbl"] = name
    out: dict[str, dict[str, str]] = {}
    for split in ("test", "valid", "train"):
        stems = [s for s, v in found.get(split, {}).items() if "img" in v]
        for base, stem in pick_one_per_base(stems).items():
            if base not in out:
                out[base] = {"split": split, "stem": stem, **found[split][stem]}
    return out


def parse_puck_labels(text: str, puck_cls: int) -> list[tuple[float, float, float, float]]:
    """Normalized (cx, cy, w, h) of puck-class lines; polygons become their bounding box; bad lines skipped."""
    boxes = []
    for raw in text.splitlines():
        t = raw.split()
        try:
            if not t or int(float(t[0])) != puck_cls:
                continue
            v = [float(x) for x in t[1:]]
        except ValueError:
            continue
        if len(v) == 4:
            boxes.append((v[0], v[1], v[2], v[3]))
        elif len(v) >= 6 and len(v) % 2 == 0:
            xs, ys = v[0::2], v[1::2]
            boxes.append(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)))
    return boxes


def dhash_bits(gray: np.ndarray) -> int:
    """64-bit dHash of an 8-row x 9-col grayscale array: bit = left pixel > right neighbour."""
    if gray.shape != (8, 9):
        raise ValueError("expected an 8x9 array")
    bits = (gray[:, :-1] > gray[:, 1:]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def image_dhash(gray: np.ndarray) -> int:
    """dHash of a full-size 2-D grayscale image (area-resized to 9x8)."""
    import cv2
    return dhash_bits(cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.float32))


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def min_hamming(h: int, pool: np.ndarray) -> int:
    """Smallest Hamming distance from h to a uint64 array (64 if the pool is empty)."""
    if pool.size == 0:
        return 64
    x = np.bitwise_xor(pool, np.uint64(h))
    return int(np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1).min())


def is_leak(h: int | list[int], pool: np.ndarray, max_dist: int = HAMMING_MAX) -> bool:
    """True if any given hash (an int or a list, e.g. original + flipped) is within max_dist of the pool."""
    hs = [h] if isinstance(h, int) else h
    return any(min_hamming(x, pool) <= max_dist for x in hs)


def image_hashes(gray: np.ndarray) -> list[int]:
    """dHash of the image and of its horizontal flip."""
    return [image_dhash(gray), image_dhash(np.ascontiguousarray(gray[:, ::-1]))]


def match_image(preds: list[Pred], gts: list[Box]) -> tuple[list[tuple[float, bool]], int]:
    """Greedy match by descending confidence. Returns ([(conf, is_tp)] per prediction, n_unmatched_gt)."""
    used = [False] * len(gts)
    out = []
    for conf, px, py in sorted(preds, key=lambda p: -p[0]):
        best, best_d = -1, 1e18
        for i, (gx, gy, gw, gh) in enumerate(gts):
            if used[i]:
                continue
            d = math.hypot(px - gx, py - gy)
            if d <= max(MIN_DIST_PX, DIAG_FACTOR * math.hypot(gw, gh)) and d < best_d:
                best, best_d = i, d
        if best >= 0:
            used[best] = True
        out.append((conf, best >= 0))
    return out, used.count(False)


def average_precision(records: list[tuple[float, bool]], n_gt: int) -> float:
    """All-point interpolated area under the precision-recall curve."""
    if n_gt == 0 or not records:
        return 0.0
    recs = sorted(records, key=lambda r: -r[0])
    tp = np.cumsum([1.0 if r[1] else 0.0 for r in recs])
    fp = np.cumsum([0.0 if r[1] else 1.0 for r in recs])
    rec = np.concatenate(([0.0], tp / n_gt, [1.0]))
    prec = np.concatenate(([1.0], tp / (tp + fp), [0.0]))
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    idx = np.where(rec[1:] != rec[:-1])[0]
    return float(np.sum((rec[idx + 1] - rec[idx]) * prec[idx + 1]))


def evaluate(preds: dict[str, list[Pred]], gts: dict[str, list[Box]]) -> dict:
    """Metrics over images keyed by id; gts has every test image (empty list = negative)."""
    records: list[tuple[float, bool]] = []
    n_gt = sum(len(g) for g in gts.values())
    neg = [k for k, g in gts.items() if not g]
    for k, g in gts.items():
        recs, _ = match_image(preds.get(k, []), g)
        records += recs
    res: dict = {"images": len(gts), "positive_images": len(gts) - len(neg), "negative_images": len(neg),
                 "gt_pucks": n_gt, "ap": average_precision(records, n_gt)}
    for t in THRESHOLDS:
        tp = sum(1 for c, ok in records if ok and c >= t)
        fp = sum(1 for c, ok in records if not ok and c >= t)
        res[f"recall@{t}"] = tp / n_gt if n_gt else 0.0
        res[f"precision@{t}"] = tp / (tp + fp) if tp + fp else 0.0
        res[f"tp@{t}"], res[f"fp@{t}"], res[f"fn@{t}"] = tp, fp, n_gt - tp
    flagged = sum(1 for k in neg if any(c >= 0.25 for c, _, _ in preds.get(k, [])))
    res["false_puck_image_rate@0.25"] = flagged / len(neg) if neg else 0.0
    res["recall@0.25_ci95"] = list(wilson(res["tp@0.25"], n_gt))
    return res


def parse_weights(items: list[str]) -> dict[str, str]:
    out = {}
    for it in items:
        name, sep, path = it.partition("=")
        if not sep or not name or not path:
            raise ValueError(f"--weights wants NAME=path, got {it!r}")
        out[name] = str(Path(path).expanduser())
    return out


def extract(zip_path: Path, out: Path, train_hashes: np.ndarray) -> tuple[dict[str, list[Box]], dict]:
    """Extract deduped images + puck labels to out/images|labels; drop leaks. Returns (gts in pixels, counts)."""
    import cv2
    with zipfile.ZipFile(zip_path) as zf:
        yaml_name = next((n for n in zf.namelist() if safe_member(n) and n.endswith("data.yaml")), None)
        if yaml_name is None:
            raise SystemExit("no data.yaml in zip")
        import yaml
        puck_cls = class_index(yaml.safe_load(zf.read(yaml_name))["names"], "puck")
        chosen = select_members(zf.namelist())
        (out / "images").mkdir(parents=True, exist_ok=True)
        (out / "labels").mkdir(parents=True, exist_ok=True)
        gts: dict[str, list[Box]] = {}
        leaked = unreadable = 0
        for base in sorted(chosen):
            e = chosen[base]
            data = zf.read(e["img"])
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None:
                unreadable += 1
                continue
            if is_leak(image_hashes(img), train_hashes):
                leaked += 1
                continue
            h, w = img.shape
            norm = parse_puck_labels(zf.read(e["lbl"]).decode("utf-8", "replace") if "lbl" in e else "", puck_cls)
            stem = e["stem"]
            (out / "images" / f"{stem}{PurePosixPath(e['img']).suffix.lower()}").write_bytes(data)
            (out / "labels" / f"{stem}.txt").write_text("".join(f"0 {a:.6f} {b:.6f} {c:.6f} {d:.6f}\n" for a, b, c, d in norm))
            gts[stem] = [(a * w, b * h, c * w, d * h) for a, b, c, d in norm]
    counts = {"unique_bases": len(chosen), "leaked_dropped": leaked, "unreadable": unreadable, "kept": len(gts),
              "kept_positive": sum(1 for g in gts.values() if g), "puck_class_index": puck_cls}
    return gts, counts


def hash_train_dirs(dirs: list[Path]) -> np.ndarray:
    """uint64 dHashes (original and flipped) of every image under dirs, walked recursively."""
    import cv2
    hs: list[int] = []
    for d in dirs:
        if not d.is_dir():
            print(f"warning: train dir missing: {d}", file=sys.stderr)
            continue
        for p in sorted(d.rglob("*")):
            if p.suffix.lower() in IMG_EXT:
                img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    hs += image_hashes(img)
    return np.array(hs, dtype=np.uint64)


def predict(weights: str, images: list[Path], imgsz: int, batch: int, device: str, puck_default: int = 5
            ) -> dict[str, list[Pred]]:
    """Puck predictions (conf, cx, cy in original pixels) per image stem."""
    from ultralytics import YOLO
    model = YOLO(weights)
    try:
        puck = class_index(model.names, "puck")
    except ValueError:
        puck = puck_default
    out: dict[str, list[Pred]] = {}
    paths = [str(p) for p in images]
    for i in range(0, len(paths), batch):  # a list source is loaded as one batch by ultralytics, so chunk it
        for r in model.predict(paths[i:i + batch], imgsz=imgsz, conf=PRED_CONF, batch=batch,
                               device=device, stream=True, verbose=False):
            b = r.boxes
            cls, conf, xywh = b.cls.cpu().numpy(), b.conf.cpu().numpy(), b.xywh.cpu().numpy()
            out[Path(r.path).stem] = [(float(c), float(x[0]), float(x[1])) for k, c, x in zip(cls, conf, xywh) if int(k) == puck]
    return out


def format_table(results: dict[str, dict]) -> str:
    cols = ["model", "imgs", "gt", "R@.25", "P@.25", "R@.5", "P@.5", "AP", "negFP@.25", "R@.25 CI95"]
    rows = [cols]
    for n, r in results.items():
        lo, hi = r["recall@0.25_ci95"]
        rows.append([n, str(r["images"]), str(r["gt_pucks"]), f"{r['recall@0.25']:.3f}", f"{r['precision@0.25']:.3f}",
                     f"{r['recall@0.5']:.3f}", f"{r['precision@0.5']:.3f}", f"{r['ap']:.3f}",
                     f"{r['false_puck_image_rate@0.25']:.3f}", f"{lo:.3f}-{hi:.3f}"])
    w = [max(len(row[i]) for row in rows) for i in range(len(cols))]
    return "\n".join("  ".join(c.ljust(w[i]) for i, c in enumerate(row)) for row in rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", action="append", metavar="NAME=path")
    ap.add_argument("--extra-hashes", action="append", default=[], metavar="FILE.npy",
                    help="precomputed uint64 dHashes added to the training set (repeatable)")
    ap.add_argument("--hash-dir", action="append", default=[], metavar="DIR",
                    help="with --save-hashes: hash every image under DIR (incl. flips), save .npy, exit")
    ap.add_argument("--save-hashes", metavar="OUT.npy")
    ap.add_argument("--zip", default="~/goalie_data/ext/rf_ice-metrica/export.zip")
    ap.add_argument("--out", default="~/goalie_data/outside_test")
    ap.add_argument("--train-dirs", nargs="+", default=["~/goalie_data/ext_built"])
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--report", default="~/goalie_eval/reports/outside_test.json")
    a = ap.parse_args()
    if a.hash_dir or a.save_hashes:
        if not (a.hash_dir and a.save_hashes):
            ap.error("--hash-dir and --save-hashes go together")
        hs = hash_train_dirs([Path(d).expanduser() for d in a.hash_dir])
        np.save(Path(a.save_hashes).expanduser(), hs)
        print(f"saved {hs.size} hashes to {a.save_hashes}")
        return
    if not a.weights:
        ap.error("--weights is required")
    weights = parse_weights(a.weights)
    out, report = Path(a.out).expanduser(), Path(a.report).expanduser()
    pool = np.concatenate([hash_train_dirs([Path(d).expanduser() for d in a.train_dirs])]
                          + [np.load(Path(f).expanduser()).astype(np.uint64) for f in a.extra_hashes])
    gts, counts = extract(Path(a.zip).expanduser(), out, pool)
    counts["train_images_hashed"] = int(pool.size)
    print(f"extract: {counts}")
    by_stem = {p.stem: p for p in (out / "images").iterdir()}
    images = [by_stem[k] for k in sorted(gts)]
    results = {}
    for name, w in weights.items():
        preds = predict(w, images, a.imgsz, a.batch, a.device)
        results[name] = evaluate(preds, gts)
    print(format_table(results))
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"leak_check": counts, "imgsz": a.imgsz, "models": results}, indent=2))
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
