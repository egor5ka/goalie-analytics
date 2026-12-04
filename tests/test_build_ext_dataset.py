import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import build_ext_dataset as b  # noqa: E402


def jpeg(w, h):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (90, 90, 90)).save(buf, "JPEG")
    return buf.getvalue()


def make_zip(path, items, size=(64, 64)):
    """items: {'split/stem.jpg': label text or None}."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for name, label in items.items():
            split, stem = name.split("/")
            z.writestr(f"{split}/images/{stem}.jpg", jpeg(*size))
            if label is not None:
                z.writestr(f"{split}/labels/{stem}.txt", label)


def make_ext(root, n4=6):
    make_zip(root / "rf_puck-detection-wmxyl/export.zip", {
        "train/a.rf.h1": "0 0.5 0.5 0.01 0.02\n1 0.2 0.2 0.01 0.02\n",
        "test/b.rf.h2": None,
        "valid/c.rf.h3": "1 0.3 0.3 0.01 0.01\n",
    })
    items = {}
    for i in range(n4):
        for h in ("z9", "a1"):
            items[f"train/p{i}.rf.{h}"] = "0 0.5 0.5 0.01 0.01\n"
    items["train/a.rf.zz"] = "0 0.1 0.1 0.01 0.01\n"  # base 'a' overlaps wmxyl
    items["valid/v.rf.q"] = "0 0.1 0.1 0.01 0.01\n"
    make_zip(root / "rf_puck-detection-4/export.zip", items, size=(128, 128))
    make_zip(root / "rf_goalie-cam-puck/export.zip", {"valid/g.rf.k": "0 0.5 0.5 0.02 0.02\n", "train/h.rf.k": ""})


class TestPure(unittest.TestCase):
    def test_base_and_choice(self):
        self.assertEqual(b.base_name("img_1.rf.0ab9F"), "img_1")
        self.assertEqual(b.base_name("plain"), "plain")
        got = b.pick_one_per_base(["x.rf.z9", "x.rf.a1", "y.rf.b"])
        self.assertEqual(got, {"x": "x.rf.a1", "y": "y.rf.b"})

    def test_overlap_and_determinism(self):
        stems = [f"p{i}.rf.{h}" for i in range(20) for h in ("a", "b")] + ["o.rf.a"]
        c1 = b.choose_puck4(stems, {"o"}, 5, seed=0)
        self.assertEqual(c1, b.choose_puck4(list(reversed(stems)), {"o"}, 5, seed=0))
        self.assertEqual(len(c1), 5)
        self.assertTrue(all(s.endswith(".rf.a") and not s.startswith("o") for s in c1))
        self.assertEqual(len(b.choose_puck4(stems, set(), 999)), 21)

    def test_remap(self):
        lines, bad = b.remap_label_text("0 0.5 0.5 0.1 0.2\n1 0.1 0.1 0.2 0.2\nbad\n\n")
        self.assertEqual(lines[0].split()[0], "5")
        self.assertEqual(lines[1].split()[0], "5")
        self.assertEqual((len(lines), bad), (2, 1))
        poly, _ = b.remap_label_text("0 0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3")
        self.assertEqual(poly, ["5 0.200000 0.200000 0.200000 0.200000"])

    def test_zip_path_validation(self):
        for bad in ("/abs/x", "../x", "train/../../x", "C:/x"):
            self.assertFalse(b.safe_member(bad), bad)
        self.assertTrue(b.safe_member("train/images/a.jpg"))
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("../evil.jpg", b"x")
        with self.assertRaises(ValueError):
            b.index_zip(zipfile.ZipFile(io.BytesIO(buf.getvalue())))

    def test_result_lines_filters_and_clips(self):
        lines = b.result_lines([5, 4, 3, 1, 2], [0.9, 0.9, 0.9, 0.3, 0.9],
                               [[0, 0, 1, 1], [-0.1, 0.2, 0.5, 1.2], [0.1, 0.1, 0.2, 0.3],
                                [0, 0, 1, 1], [0.5, 0.5, 0.5, 0.6]])
        self.assertEqual([l.split()[0] for l in lines], ["4", "3"])
        self.assertEqual(lines[0], "4 0.250000 0.600000 0.500000 0.800000")


class TestBuild(unittest.TestCase):
    def build(self, tmp, **kw):
        make_ext(tmp / "ext")
        return b.build(tmp / "ext", tmp / "out", kw.get("weights"), 3, "cpu", 2)

    def test_build_no_pseudo(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            st = self.build(tmp)
            train = (tmp / "out/ext_train.txt").read_text().split()
            val = (tmp / "out/ext_val.txt").read_text().split()
            self.assertEqual(len(val), 1)
            self.assertIn("wmxyl_c.rf.h3", val[0])
            self.assertEqual(len(train), 2 + 3 + 2)  # wmxyl train+test, puck4 sample, goalie-cam all
            self.assertTrue(all(Path(p).is_absolute() and Path(p).exists() for p in train + val))
            self.assertFalse(any("puck4_a.rf" in p for p in train))
            self.assertFalse(any("puck4_v.rf" in p for p in train))  # puck4 valid split not used
            lbl = (tmp / "out/wmxyl/labels/wmxyl_a.rf.h1.txt").read_text().split("\n")
            self.assertEqual([l.split()[0] for l in lbl if l], ["5", "5"])
            self.assertEqual((tmp / "out/wmxyl/labels/wmxyl_b.rf.h2.txt").read_text(), "")
            self.assertEqual(st["empty"]["wmxyl/train"], 1)
            self.assertEqual(st["empty"]["goaliecam/train"], 2 - 1)
            self.assertEqual(st["puck_boxes"]["wmxyl/train"], 2)

    def test_resize_keeps_labels(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self.build(tmp)
            img = next((tmp / "out/puck4/images").glob("*.jpg"))
            self.assertEqual(Image.open(img).size, (1280, 720))
            lbl = tmp / "out/puck4/labels" / (img.stem + ".txt")
            self.assertEqual(lbl.read_text(), "5 0.500000 0.500000 0.010000 0.010000\n")

    def test_pseudo_with_mock_model(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)

            def model(paths, **kw):
                self.assertEqual(kw["conf"], 0.5)
                boxes = SimpleNamespace(cls=[4, 5], conf=[0.8, 0.9], xyxyn=[[0.1, 0.1, 0.3, 0.5], [0, 0, 1, 1]])
                return [SimpleNamespace(boxes=boxes) for _ in paths]

            make_ext(tmp / "ext")
            imgs = [tmp / "out/wmxyl/images/x.jpg"]
            (tmp / "out/wmxyl/images").mkdir(parents=True)
            (tmp / "out/wmxyl/labels").mkdir()
            imgs[0].write_bytes(jpeg(8, 8))
            (tmp / "out/wmxyl/labels/x.txt").write_text("5 0.5 0.5 0.1 0.1\n")
            cnt = b.add_pseudo(model, imgs, batch=2, device="cpu")
            self.assertEqual(dict(cnt), {4: 1})
            self.assertEqual((tmp / "out/wmxyl/labels/x.txt").read_text().split("\n")[:2],
                             ["5 0.5 0.5 0.1 0.1", "4 0.200000 0.300000 0.200000 0.400000"])


class TestMerge(unittest.TestCase):
    def test_idempotent_and_val_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            out, bundle = tmp / "out", tmp / "bundle"
            out.mkdir()
            (bundle / "data").mkdir(parents=True)
            (out / "ext_train.txt").write_text("/e/t1.jpg\n/e/t2.jpg\n")
            (out / "ext_val.txt").write_text("/e/v1.jpg\n")
            for f in "AB":
                (bundle / "data" / f"{f}_train.txt").write_text("./images/y1.jpg\n")
                (bundle / "data" / f"{f}_val.txt").write_text("./images/h1.jpg\n./images/h2.jpg\n")
            for _ in range(2):
                counts = b.merge_into(bundle, out)
            self.assertEqual(counts, {"A_train.txt": 3, "A_val.txt": 1, "B_train.txt": 3, "B_val.txt": 1})
            self.assertEqual((bundle / "data/A_train.txt").read_text().split(),
                             ["./images/y1.jpg", "/e/t1.jpg", "/e/t2.jpg"])
            self.assertEqual((bundle / "data/B_val.txt").read_text().split(), ["/e/v1.jpg"])


if __name__ == "__main__":
    unittest.main()
