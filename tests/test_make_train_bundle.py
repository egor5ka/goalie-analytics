import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import make_train_bundle as m  # noqa: E402


class TestBundle(unittest.TestCase):
    def test_names_and_dedupe(self):
        y = "/x/youth/v1/images/v1_00001.jpg"
        h = "/x/hockeyai/images/abc-123.jpg"
        names = m.unique_names([y, h, y, y])
        self.assertEqual(names, {y: "v1_v1_00001.jpg", h: "abc-123.jpg"})

    def test_name_clash_raises(self):
        with self.assertRaises(SystemExit):
            m.unique_names(["/a/hockeyai/images/z.jpg", "/b/hockeyai/images/z.jpg"])

    def test_rewrite_keeps_repeats(self):
        y = "/x/youth/v3/images/a.jpg"
        h = "/x/hockeyai/images/u.jpg"
        names = m.unique_names([y, h])
        self.assertEqual(m.rewrite_lines([y, y, h], names),
                         ["./images/v3_a.jpg", "./images/v3_a.jpg", "./images/u.jpg"])

    def test_label_path(self):
        self.assertEqual(m.label_path(Path("/x/youth/v1/images/a.jpg")), Path("/x/youth/v1/labels/a.txt"))

    def test_yaml(self):
        with tempfile.TemporaryDirectory() as d:
            txt = m.yaml_text(Path(d), "A")
        self.assertIn("train: A_train.txt", txt)
        self.assertIn("val: A_val.txt", txt)
        self.assertIn("  5: puck", txt)
        self.assertIn("path: '", txt)

    def test_train_py_compiles(self):
        src = m.TRAIN_PY % {"names": m.NAMES}
        compile(src, "train.py", "exec")

    def _run_train_fold(self, argv):
        import types

        src = m.TRAIN_PY % {"names": m.NAMES}
        with tempfile.TemporaryDirectory() as d:
            here = Path(d)
            wdir = here / "runs" / "puck_A"
            (wdir / "weights").mkdir(parents=True)
            (wdir / "weights" / "last.pt").write_text("LAST")
            (wdir / "weights" / "best.pt").write_text("BEST")
            (wdir / "results.csv").write_text("epoch,metrics/mAP50(B),metrics/mAP50-95(B)\n1,0.5,0.4\n2,0.1,0.1\n")
            (here / "data").mkdir()
            (here / "out").mkdir()

            class FakeYOLO:
                def __init__(self, *_):
                    pass

                def train(self, **_):
                    return None

            fake = types.ModuleType("ultralytics")
            fake.YOLO = FakeYOLO
            ns = {"__name__": "train_test", "__file__": str(here / "train.py")}
            exec(compile(src, "train.py", "exec"), ns)
            a = types.SimpleNamespace(epochs=2, patience=1, imgsz=64, batch=1, device="cpu", fraction=1.0, keep="last")
            for k, v in argv.items():
                setattr(a, k, v)
            old = sys.modules.get("ultralytics")
            sys.modules["ultralytics"] = fake
            try:
                ns["train_fold"]("A", a, here / "out")
            finally:
                if old is None:
                    del sys.modules["ultralytics"]
                else:
                    sys.modules["ultralytics"] = old
            return (here / "out" / "puck_ft_A.pt").read_text(), (here / "out" / "summary.txt").read_text()

    def test_keep_last_default_and_best(self):
        self.assertIn('--keep", choices=["last", "best"], default="last"', m.TRAIN_PY)
        w, summary = self._run_train_fold({})
        self.assertEqual(w, "LAST")
        self.assertIn("kept last.pt", summary)
        self.assertIn("best-by-val epoch 1", summary)
        self.assertIn("val puck mAP50 0.100", summary)  # last row, not the best row
        w, summary = self._run_train_fold({"keep": "best"})
        self.assertEqual(w, "BEST")
        self.assertIn("kept best.pt", summary)
        self.assertIn("val puck mAP50 0.500", summary)
        self.assertIn('"--patience", type=int, default=0', m.TRAIN_PY)


if __name__ == "__main__":
    unittest.main()
