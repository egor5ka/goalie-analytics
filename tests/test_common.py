"""Smoke tests for src/common.py. Runs with `python3 -m unittest discover tests` (or pytest)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import common  # noqa: E402

FORMATS = {"broadcast", "fixed", "tracking", "behind_net"}
COLUMNS = ["id", "format", "title", "url", "sample_start", "sample_end", "notes"]


class LoadSourcesTest(unittest.TestCase):
    def test_columns_and_formats(self):
        rows = common.load_sources()
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(list(row), COLUMNS)
            self.assertIn(row["format"], FORMATS)

    def test_filter_by_id_keeps_csv_order(self):
        rows = common.load_sources(["v3", "v1"])
        self.assertEqual([r["id"] for r in rows], ["v1", "v3"])

    def test_unknown_id_exits(self):
        with self.assertRaises(SystemExit):
            common.load_sources(["nope"])

    def test_paths(self):
        self.assertEqual(common.raw_path("v1").name, "v1.mp4")
        self.assertEqual(common.clip_path("v1").name, "v1_sample.mp4")
        self.assertEqual(common.frames_dir("v1").name, "v1")


if __name__ == "__main__":
    unittest.main()
