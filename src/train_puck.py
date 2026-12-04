"""Fine-tune the HockeyAI detector on one fold of data/puck_ft/ (see build_puck_dataset.py).

  train_puck.py <A|B> --epochs N [--batch 4] [--imgsz 1280] [--fraction 1.0] [--tiles]
--tiles trains on data/puck_ft/<fold>_tiles (640x640 tiles; defaults imgsz 640, batch 8).
--keep last|best (default last) picks the weights copied to models/puck_ft_<fold>.pt;
last means no early stopping (patience 0), so it is the fixed final epoch.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time

from common import ROOT

BASE = ROOT / "models" / "hockeyai" / "HockeyAI_model_weight.pt"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fold", choices=["A", "B"])
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--tiles", action="store_true")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--keep", choices=["last", "best"], default="last")
    a = ap.parse_args(argv)

    a.batch = a.batch or (8 if a.tiles else 4)
    a.imgsz = a.imgsz or (640 if a.tiles else 1280)
    tag = a.fold + ("_tiles" if a.tiles else "")

    import torch
    from ultralytics import YOLO

    data = ROOT / "data" / "puck_ft" / tag / "data.yaml"
    if not data.exists():
        print(f"missing {data}; run build_puck_dataset.py first")
        return 1
    t0 = time.time()
    model = YOLO(str(BASE))
    res = model.train(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, fraction=a.fraction,
                      device="mps" if torch.backends.mps.is_available() else "cpu",
                      project=str(ROOT / "runs"), name=f"puck_{tag}", exist_ok=True, workers=2, seed=0,
                      plots=False, close_mosaic=min(3, a.epochs), **({"patience": 0} if a.keep == "last" else {}))
    best = ROOT / "runs" / f"puck_{tag}" / "weights" / f"{a.keep}.pt"
    out = ROOT / "models" / f"puck_ft_{a.fold}.pt"
    shutil.copyfile(best, out)
    results = getattr(res, "results_dict", {}) or {}
    names = getattr(res, "names", {}) or {}
    puck = next((k for k, v in names.items() if str(v).lower() == "puck"), None)
    box = getattr(res, "box", None)
    cls_idx = [int(i) for i in getattr(box, "ap_class_index", [])]
    if puck in cls_idx:
        print(f"val puck mAP50 {float(box.ap50[cls_idx.index(puck)]):.3f}")
    print("val metrics:", {k: round(float(v), 4) for k, v in results.items() if "mAP50(B)" in k or "precision" in k or "recall" in k})
    print(f"{out.relative_to(ROOT)} written; total {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
