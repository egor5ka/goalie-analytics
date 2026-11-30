"""Tests for pure helpers in probe.py, download.py and make_samples.py."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import download  # noqa: E402
import make_samples  # noqa: E402
import probe  # noqa: E402


class ParseFpsTest(unittest.TestCase):
    def test_avg(self):
        self.assertAlmostEqual(probe.parse_fps({"avg_frame_rate": "30000/1001"}), 29.97, places=2)

    def test_zero_falls_back_to_r_frame_rate(self):
        self.assertEqual(probe.parse_fps({"avg_frame_rate": "0/0", "r_frame_rate": "25/1"}), 25.0)

    def test_both_bad(self):
        self.assertEqual(probe.parse_fps({"avg_frame_rate": "0/0", "r_frame_rate": "abc"}), 0.0)
        self.assertEqual(probe.parse_fps({}), 0.0)


class DiskSpaceTest(unittest.TestCase):
    def test_parse_size(self):
        self.assertAlmostEqual(download.parse_size_gb("2000000000\n"), 2.0)
        self.assertIsNone(download.parse_size_gb("NA\n"))
        self.assertIsNone(download.parse_size_gb(""))

    def test_has_space_with_estimate(self):
        self.assertTrue(download.has_space(download.MIN_FREE_GB + 2.7, 2.7))
        self.assertFalse(download.has_space(download.MIN_FREE_GB + 2.6, 2.7))

    def test_has_space_fallback(self):
        need = download.MIN_FREE_GB + download.FALLBACK_SIZE_GB
        self.assertTrue(download.has_space(need, None))
        self.assertFalse(download.has_space(need - 0.1, None))

    def test_missing_program_is_failed_result(self):
        r = download.run_cmd(["definitely-not-a-real-program-xyz"])
        self.assertNotEqual(r.returncode, 0)


class FramesStaleTest(unittest.TestCase):
    def test_stale_logic(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            clip, frames = d / "c.mp4", d / "frames"
            clip.write_bytes(b"x")
            self.assertTrue(make_samples.frames_stale(clip, frames))  # missing
            frames.mkdir()
            self.assertTrue(make_samples.frames_stale(clip, frames))  # empty
            (frames / "a.jpg").write_bytes(b"x")
            os.utime(clip, (1000, 1000))
            os.utime(frames, (2000, 2000))
            self.assertFalse(make_samples.frames_stale(clip, frames))
            os.utime(clip, (3000, 3000))
            self.assertTrue(make_samples.frames_stale(clip, frames))


if __name__ == "__main__":
    unittest.main()
