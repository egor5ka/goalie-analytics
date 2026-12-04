"""Build a self-contained GPU training bundle: data/train_bundle/ and data/train_bundle.zip.

Usage: python3 src/make_train_bundle.py
Copies every image/label referenced by the A/B lists of data/puck_ft (non-tiled) as real files.
"""

from __future__ import annotations

import random
import shutil
import sys
import zipfile
from pathlib import Path

from common import ROOT

PUCK_FT = ROOT / "data" / "puck_ft"
BUNDLE = ROOT / "data" / "train_bundle"
ZIP = ROOT / "data" / "train_bundle.zip"
BASE_WEIGHTS = ROOT / "models" / "hockeyai" / "HockeyAI_model_weight.pt"
FOLDS = ("A", "B")
NAMES = ["centriod", "faceoff", "goal", "goalie", "player", "puck", "referee"]


def bundle_name(src: Path) -> str:
    """Youth files become <id>_<jpgname> (id = folder above images/); HockeyAI keeps its uuid name."""
    parts = src.parts
    if "youth" in parts:
        return f"{parts[parts.index('youth') + 1]}_{src.name}"
    return src.name


def label_path(img: Path) -> Path:
    return img.parent.parent / "labels" / (img.stem + ".txt")


def rewrite_lines(lines: list[str], names: dict[str, str]) -> list[str]:
    """Map source image paths to ./images/<name>.jpg, keeping repeats and order."""
    return [f"./images/{names[ln]}" for ln in lines]


def read_list(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def unique_names(paths: list[str]) -> dict[str, str]:
    """source line -> bundle file name; raises if two different sources collide."""
    out: dict[str, str] = {}
    seen: dict[str, str] = {}
    for p in paths:
        if p in out:
            continue
        n = bundle_name(Path(p))
        real = str(Path(p).resolve())
        if n in seen and seen[n] != real:
            raise SystemExit(f"name clash: {n} from {p} and {seen[n]}")
        seen[n] = real
        out[p] = n
    return out


def yaml_text(path: Path, fold: str) -> str:
    """Dataset yaml with an absolute (posix-style) path; used by bundle/train.py too."""
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    return f"path: '{path.resolve().as_posix()}'\ntrain: {fold}_train.txt\nval: {fold}_val.txt\nnames:\n{names}\n"


TRAIN_PY = r'''"""Fine-tune the puck detector on folds A and B at full resolution, then delete the images.

Usage: python train.py [--folds A B] [--epochs 30] [--patience 0] [--imgsz 1280] [--batch -1]
                       [--device 0] [--keep last|best] [--keep-data]
Keeps the final-epoch weights (last.pt) unless --keep best (best-by-val epoch).
--patience 0 (default) = never stop early, so last.pt is the fixed final epoch; use e.g. 10 with --keep best.
Results go to out/ (puck_ft_<fold>.pt, results_<fold>.csv, summary.txt, train.log).
"""
import argparse
import csv
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = %(names)r


def yaml_text(path, fold):
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    return f"path: '{path.resolve().as_posix()}'\ntrain: {fold}_train.txt\nval: {fold}_val.txt\nnames:\n{names}\n"


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, s):
        self.stream.write(s)
        self.log.write(s)
        self.log.flush()

    def flush(self):
        self.stream.flush()

    def isatty(self):
        return False


def is_cuda_device(device):
    d = str(device).lower()
    return d.startswith("cuda") or d.replace(",", "").isdigit()


def check_cuda(device):
    import torch
    print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
    if not is_cuda_device(device):
        print(f"device={device}: CUDA check skipped")
        return True
    if not torch.cuda.is_available():
        print("\nERROR: CUDA is not available to torch, so training would run on the CPU (far too slow).\n"
              "Install the CUDA build of torch, e.g.\n"
              "  pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124\n"
              "(pick cu121 / cu124 / cu126 to match `nvidia-smi`; see README.txt).")
        return False
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name} | VRAM {p.total_memory / 2**30:.1f} GiB")
    return True


def read_results(csv_path):
    with open(csv_path, newline="") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    return rows


def summarize(rows):
    """(epochs run, best epoch (1-based), puck mAP50 or nan). Best = max 0.1*mAP50 + 0.9*mAP50-95 like ultralytics."""
    def f(r, k):
        try:
            return float(r[k])
        except (KeyError, ValueError):
            return float("nan")
    if not rows:
        return 0, 0, float("nan")
    fit = [0.1 * f(r, "metrics/mAP50(B)") + 0.9 * f(r, "metrics/mAP50-95(B)") for r in rows]
    best = max(range(len(rows)), key=lambda i: fit[i] if fit[i] == fit[i] else -1)
    return len(rows), best + 1, f(rows[best], "metrics/mAP50(B)")


def train_fold(fold, a, out):
    from ultralytics import YOLO
    t0 = time.time()
    yaml = HERE / "data" / f"{fold}.yaml"
    yaml.write_text(yaml_text(HERE / "data", fold))
    model = YOLO(str(HERE / "base.pt"))
    kw = dict(data=str(yaml), epochs=a.epochs, patience=a.patience, imgsz=a.imgsz, batch=a.batch,
              device=a.device, project=str(HERE / "runs"), name=f"puck_{fold}", exist_ok=True, seed=0,
              workers=4, plots=False, close_mosaic=min(3, a.epochs))
    if a.fraction < 1:
        kw["fraction"] = a.fraction
    res = model.train(**kw)
    wdir = HERE / "runs" / f"puck_{fold}"
    shutil.copyfile(wdir / "weights" / f"{a.keep}.pt", out / f"puck_ft_{fold}.pt")
    shutil.copyfile(wdir / "results.csv", out / f"results_{fold}.csv")
    rows = read_results(wdir / "results.csv")
    epochs, best, map50 = summarize(rows)
    if a.keep == "last":  # val mAP50 of the kept (final) epoch, from results.csv
        map50 = summarize(rows[-1:])[2]
    else:
        box = getattr(res, "box", None)
        try:  # per-class puck AP50 from the final validation (best-by-val weights), if available
            idx = [int(i) for i in box.ap_class_index]
            if 5 in idx:
                map50 = float(box.ap50[idx.index(5)])
        except Exception:
            pass
    line = f"fold {fold}: kept {a.keep}.pt, epochs {epochs}, best-by-val epoch {best}, val puck mAP50 {map50:.3f}, {(time.time() - t0) / 60:.1f} min"
    print(line)
    with open(out / "summary.txt", "a") as f:
        f.write(line + "\n")


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["A", "B"], choices=["A", "B"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=0, help="0 = no early stopping")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=-1)
    ap.add_argument("--device", default="0")
    ap.add_argument("--keep", choices=["last", "best"], default="last", help="which weights to keep (default last)")
    ap.add_argument("--keep-data", action="store_true")
    ap.add_argument("--fraction", type=float, default=1.0, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    log = open(out / "train.log", "a", encoding="utf-8")
    sys.stdout, sys.stderr = Tee(sys.__stdout__, log), Tee(sys.__stderr__, log)
    failed = False
    try:
        if not check_cuda(a.device):
            return 1
        for fold in a.folds:
            try:
                train_fold(fold, a, out)
            except Exception:
                failed = True
                traceback.print_exc()
                with open(out / "summary.txt", "a") as f:
                    f.write(f"fold {fold}: FAILED (see train.log)\n")
    finally:
        if a.keep_data:
            print("--keep-data: data/ and runs/ left in place; delete them yourself when done.")
        else:
            for d in ("data", "runs"):
                shutil.rmtree(HERE / d, ignore_errors=True)
            print("Training images deleted (data/, runs/).")
        print(f"\nDone{' (with failures)' if failed else ''}. Copy this folder back: {out}")
        print("Files: " + ", ".join(sorted(p.name for p in out.iterdir())))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
'''

README = """Puck detector fine-tune bundle
==============================

What it is: trains the two puck fine-tune folds (A and B) at full 1280 px from base.pt
(HockeyAI weights, MIT) and leaves small result files in out/.

FOOTAGE RULE: the images are internal testing only. train.py deletes data/ and runs/ when
it finishes (even after errors). Don't copy data/ anywhere else.

Setup (needs an NVIDIA GPU)
---------------------------
1. Unzip, open a terminal in the train_bundle folder.
2. Create a venv:
     Windows:  py -m venv venv        then   venv\\Scripts\\activate
     Linux:    python3 -m venv venv   then   source venv/bin/activate
3. pip install ultralytics==8.4.223
4. Install the CUDA build of torch. Run `nvidia-smi` and read "CUDA Version" top right,
   then pick the closest line that is not newer than it:
     pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu121
     pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124
     pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126
5. python train.py          (options: --folds A B  --epochs 30  --patience 0  --batch -1  --keep last|best)

Time per epoch is unknown; the progress bar prints it. If out of memory, try --batch 8 or 4.

When done
---------
Copy the out/ folder (~100 MB: puck_ft_A.pt, puck_ft_B.pt, results_*.csv, summary.txt,
train.log) back to the Mac:
  puck_ft_*.pt  -> models/
  the rest      -> reports/
"""


def copy_unique(srcs: dict[str, str], img_dir: Path, lbl_dir: Path) -> None:
    for p, n in srcs.items():
        src = Path(p).resolve()
        shutil.copyfile(src, img_dir / n)
        lbl = label_path(Path(p)).resolve()
        if lbl.exists():  # background images have no/empty label
            shutil.copyfile(lbl, lbl_dir / (Path(n).stem + ".txt"))


def build() -> None:
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    data = BUNDLE / "data"
    img_dir, lbl_dir = data / "images", data / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir()
    lists = {(f, s): read_list(PUCK_FT / f / f"{s}.txt") for f in FOLDS for s in ("train", "val")}
    allp = [p for v in lists.values() for p in v]
    names = unique_names(allp)
    copy_unique(names, img_dir, lbl_dir)
    for (f, s), lines in lists.items():
        new = rewrite_lines(lines, names)
        if s == "train":
            random.Random(0).shuffle(new)
        (data / f"{f}_{s}.txt").write_text("\n".join(new) + "\n")
        n_y = sum("youth" in ln for ln in lines)
        print(f"{f} {s}: {len(lines)} lines ({n_y} youth, {len(lines) - n_y} HockeyAI), "
              f"{len(set(lines))} unique images")
    for f in FOLDS:
        (data / f"{f}.yaml").write_text(yaml_text(data, f))
    shutil.copyfile(BASE_WEIGHTS, BUNDLE / "base.pt")
    (BUNDLE / "train.py").write_text(TRAIN_PY % {"names": NAMES})
    (BUNDLE / "README.txt").write_text(README)
    print(f"{len(names)} unique images copied")


def make_zip() -> None:
    ZIP.unlink(missing_ok=True)
    n = 0
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(BUNDLE.rglob("*")):
            if p.is_file():
                comp = zipfile.ZIP_STORED if p.suffix in (".jpg", ".pt") else zipfile.ZIP_DEFLATED
                z.write(p, Path("train_bundle") / p.relative_to(BUNDLE), compress_type=comp)
                n += 1
    print(f"{ZIP.relative_to(ROOT)}: {n} files, {ZIP.stat().st_size / 2**20:.1f} MiB")


def main(argv: list[str]) -> int:
    build()
    make_zip()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
