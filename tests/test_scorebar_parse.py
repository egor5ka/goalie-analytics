"""Tests for src/scorebar_parse.py with synthetic tokens only."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import scorebar_parse as sp  # noqa: E402
from scorebar_parse import ScoreRead  # noqa: E402


def toks(*texts: str) -> list[tuple[str, float, float]]:
    """Tokens spaced left to right in the given order."""
    return [(t, 100.0 * (i + 1), 0.9) for i, t in enumerate(texts)]


def sr(home=None, away=None, period=None, clock_s=None) -> ScoreRead:
    return ScoreRead(home=home, away=away, period=period, clock_s=clock_s)


class ClockTest(unittest.TestCase):
    def clock(self, text: str):
        r = sp.parse_scorebar(toks(text))
        return None if r is None else r.clock_s

    def test_forms(self):
        self.assertEqual(self.clock("12:05"), 725)
        self.assertEqual(self.clock("5:07"), 307)
        self.assertEqual(self.clock("00:59"), 59)

    def test_ocr_confusions(self):
        self.assertEqual(self.clock("l2:O5"), 725)
        self.assertEqual(self.clock("1S:4B"), 948)
        self.assertEqual(self.clock("12.05"), 725)
        self.assertEqual(self.clock("12;05"), 725)

    def test_tenths(self):
        self.assertAlmostEqual(self.clock("45.3"), 45.3)

    def test_invalid_seconds_and_letters_only(self):
        self.assertIsNone(self.clock("12:75"))
        self.assertIsNone(self.clock("SB:OO"))


class PeriodTest(unittest.TestCase):
    def period(self, *texts: str):
        r = sp.parse_scorebar(toks(*texts))
        return None if r is None else r.period

    def test_forms(self):
        for text, want in [("1st", 1), ("2nd", 2), ("3rd", 3), ("OT", 4), ("P1", 1), ("P3", 3),
                           ("1 ПЕР", 1), ("2-й", 2), ("П3", 3), ("ПЕРИОД 2", 2)]:
            with self.subTest(text=text):
                self.assertEqual(self.period(text), want)

    def test_lone_digit_next_to_period_word(self):
        self.assertEqual(self.period("ПЕР", "2"), 2)
        self.assertEqual(self.period("3", "PERIOD"), 3)

    def test_lone_digit_not_period_without_word(self):
        self.assertIsNone(self.period("2"))

    def test_period_not_taken_as_score(self):
        r = sp.parse_scorebar(toks("3", "2nd", "12:00", "1"))
        self.assertEqual((r.home, r.away, r.period), (3, 1, 2))


class ScoreTest(unittest.TestCase):
    def test_clock_between_scores(self):
        r = sp.parse_scorebar(toks("2", "12:05", "1"))
        self.assertEqual((r.home, r.away, r.clock_s), (2, 1, 725))
        self.assertTrue(r.ok)

    def test_ordered_by_x_not_list_order(self):
        r = sp.parse_scorebar([("1", 500.0, 0.9), ("4", 100.0, 0.9), ("07:30", 300.0, 0.9)])
        self.assertEqual((r.home, r.away), (4, 1))

    def test_team_names_ignored_and_range(self):
        r = sp.parse_scorebar(toks("CSKA", "2", "1st", "10:00", "0", "DYN"))
        self.assertEqual((r.home, r.away, r.period), (2, 0, 1))
        r = sp.parse_scorebar(toks("99", "5"))
        self.assertEqual((r.home, r.away), (5, None))

    def test_zero_score(self):
        r = sp.parse_scorebar(toks("0", "20:00", "0", "1st"))
        self.assertEqual((r.home, r.away), (0, 0))
        self.assertTrue(r.ok)


class MissingPartsTest(unittest.TestCase):
    def test_no_tokens(self):
        self.assertIsNone(sp.parse_scorebar([]))

    def test_no_clock(self):
        r = sp.parse_scorebar(toks("2", "1"))
        self.assertFalse(r.ok)
        self.assertIsNone(r.clock_s)

    def test_one_score(self):
        r = sp.parse_scorebar(toks("2", "12:05"))
        self.assertFalse(r.ok)
        self.assertIsNone(r.away)

    def test_clock_only(self):
        self.assertFalse(sp.parse_scorebar(toks("12:05")).ok)


class ConsistencyTest(unittest.TestCase):
    def reads(self, specs, step=1):
        return [(i * step, sr(period=p, clock_s=c)) for i, (p, c) in enumerate(specs)]

    def cons(self, specs, step=1):
        return sp.clock_consistency(self.reads(specs, step))

    def test_countdown_and_hold(self):
        c = self.cons([(1, 300), (1, 298), (1, 298), (1, 296)])
        self.assertEqual((c["consistent_pct"], c["pairs"], c["jumps"], c["increases"]), (100.0, 3, 0, 0))

    def test_exact_gap_drop_ok_and_gap_plus_one(self):
        self.assertEqual(self.cons([(1, 300), (1, 298)])["consistent_pct"], 100.0)  # g=2
        self.assertEqual(self.cons([(1, 300), (1, 297)])["consistent_pct"], 100.0)  # g+1
        c = self.cons([(1, 300), (1, 296)])  # drop 4 > g+1 = 3
        self.assertEqual((c["consistent_pct"], c["jumps"]), (0.0, 1))

    def test_gap_scales_with_frame_distance(self):
        c = self.cons([(1, 300), (1, 290)], step=5)  # g = 10
        self.assertEqual(c["consistent_pct"], 100.0)

    def test_increase(self):
        c = self.cons([(1, 300), (1, 298), (1, 500), (1, 498)])
        self.assertAlmostEqual(c["consistent_pct"], 200 / 3)
        self.assertEqual((c["increases"], c["jumps"]), (1, 0))

    def test_period_change(self):
        c = self.cons([(1, 2), (2, 1200), (2, 1198)])
        self.assertEqual(c["consistent_pct"], 100.0)

    def test_period_decrease_inconsistent(self):
        self.assertEqual(self.cons([(2, 100), (1, 90)])["consistent_pct"], 0.0)

    def test_unknown_period(self):
        c = self.cons([(None, 100), (1, 98), (None, 99)])
        self.assertEqual(c["consistent_pct"], 50.0)

    def test_missing_clock_pairs_skipped_and_nan(self):
        r = [(0, sr(clock_s=100)), (1, sr()), (2, sr(clock_s=98))]
        c = sp.clock_consistency(r)
        self.assertTrue(math.isnan(c["consistent_pct"]))
        self.assertEqual(c["pairs"], 0)
        self.assertTrue(math.isnan(sp.clock_consistency([])["consistent_pct"]))


class ScoreChangesTest(unittest.TestCase):
    def reads(self, scores):
        return [(i, sr(h, a, clock_s=100)) for i, (h, a) in enumerate(scores)]

    def test_single_blip_ignored(self):
        r = self.reads([(0, 0)] * 3 + [(1, 0)] + [(0, 0)] * 3)
        self.assertEqual(sp.score_changes(r), ([], 0, []))

    def test_misread_then_return_no_change(self):
        r = self.reads([(0, 0)] * 3 + [(3, 0)] * 4 + [(0, 0)] * 3)
        self.assertEqual(sp.score_changes(r), ([], 1, []))

    def test_plus_two_rejected(self):
        r = self.reads([(0, 0)] * 3 + [(2, 0)] * 3)
        self.assertEqual(sp.score_changes(r), ([], 1, []))

    def test_both_sides_and_decrease_rejected(self):
        r = self.reads([(1, 1)] * 3 + [(2, 2)] * 3 + [(0, 1)] * 3)
        self.assertEqual(sp.score_changes(r), ([], 2, []))

    def test_two_real_goals_in_a_row(self):
        r = self.reads([(0, 0)] * 3 + [(1, 0)] * 3 + [(1, 1)] * 3)
        self.assertEqual(sp.score_changes(r), ([(3, (1, 0)), (6, (1, 1))], 0, []))

    def test_misread_baseline_corrected_then_goal_detected(self):
        r = self.reads([(3, 0)] * 10 + [(0, 0)] * 10 + [(1, 0)] * 3)
        changes, rejected, rebases = sp.score_changes(r)
        self.assertEqual(rebases, [(10, (0, 0))])
        self.assertEqual(changes, [(20, (1, 0))])
        self.assertEqual(rejected, 1)

    def test_short_rejected_run_does_not_rebaseline(self):
        r = self.reads([(0, 0)] * 3 + [(3, 0)] * 9 + [(0, 0)] * 3 + [(1, 0)] * 3)
        changes, rejected, rebases = sp.score_changes(r)
        self.assertEqual((rebases, rejected), ([], 1))
        self.assertEqual(changes, [(15, (1, 0))])

    def test_unscored_reads_skipped(self):
        r = [(0, sr(0, 0)), (1, sr(0, 0)), (2, sr()), (3, sr(0, 0)), (4, sr(0, 1)),
             (5, sr(0, 1)), (6, sr(0, 1))]
        self.assertEqual(sp.score_changes(r), ([(4, (0, 1))], 0, []))

    def test_min_repeat_param(self):
        r = self.reads([(0, 0), (1, 0)])
        self.assertEqual(sp.score_changes(r, min_repeat=1), ([(1, (1, 0))], 0, []))


class MatchGoalsTest(unittest.TestCase):
    def match(self, det, known=100):
        return sp.match_goals([det], [known], (0, 1000))["matched"]

    def test_window_edges(self):
        self.assertEqual(self.match(96), 1)   # -4
        self.assertEqual(self.match(95), 0)   # -5
        self.assertEqual(self.match(140), 1)  # +40
        self.assertEqual(self.match(141), 0)  # +41

    def test_counts(self):
        m = sp.match_goals([100, 700], [95, 500], (0, 1000))
        self.assertEqual(m, {"known_in_window": 2, "matched": 1, "misses": 1, "false_positives": 1})
        m = sp.match_goals([110], [100], (0, 1000))
        self.assertEqual(m, {"known_in_window": 1, "matched": 1, "misses": 0, "false_positives": 0})

    def test_outside_window_ignored(self):
        m = sp.match_goals([], [50, 500], (100, 600))
        self.assertEqual((m["known_in_window"], m["misses"]), (1, 1))

    def test_one_detection_matches_once(self):
        m = sp.match_goals([100], [95, 105], (0, 1000))
        self.assertEqual((m["matched"], m["misses"]), (1, 1))


class HmsTest(unittest.TestCase):
    def test_roundtrip(self):
        self.assertEqual(sp.parse_hms("00:13:47"), 827)
        self.assertEqual(sp.parse_hms("01:00:00"), 3600)
        self.assertEqual(sp.fmt_hms(827), "00:13:47")
        self.assertEqual(sp.fmt_hms(3661), "01:01:01")
        self.assertEqual(sp.fmt_hms(sp.parse_hms("10:59:59")), "10:59:59")


if __name__ == "__main__":
    unittest.main()
