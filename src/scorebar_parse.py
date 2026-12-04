"""Pure parsing of OCR tokens from a broadcast score bar (no cv2 / easyocr imports).

A token is ``(text, x_center, confidence)``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

Token = tuple[str, float, float]

_DIGITISH = "0-9OolI|SB"
_DIGIT_MAP = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "|": "1", "S": "5", "B": "8"})
_EDGE_B = r"(?<![0-9A-Za-z])"
_EDGE_A = r"(?![0-9A-Za-z])"
_CLOCK_RE = re.compile(
    rf"{_EDGE_B}([{_DIGITISH}]{{1,2}})[:.;]([{_DIGITISH}]{{2}}){_EDGE_A}"
)
_TENTHS_RE = re.compile(rf"{_EDGE_B}([{_DIGITISH}]{{1,2}})[.,]([0-9]){_EDGE_A}")
_PERIOD_RES: list[tuple[re.Pattern[str], int | None]] = [
    (re.compile(r"(?<!\d)([1-3])\s*(?:st|nd|rd)\b", re.I), None),
    (re.compile(r"\b(?:OT|ОТ)\b", re.I), 4),
    (re.compile(r"\b[PРП]([1-3])(?!\d)", re.I), None),
    (re.compile(r"ПЕРИОД\s*([1-3])", re.I), None),
    (re.compile(r"(?<!\d)([1-3])\s*-?\s*(?:ПЕР|Й\b)", re.I), None),
]
_PERIOD_WORD_RE = re.compile(r"ПЕР|PERIOD|\bPER\b", re.I)
_INT_RE = re.compile(r"(?<![\w.:,])(\d{1,2})(?![\w.:,])")


@dataclass
class ScoreRead:
    home: int | None = None
    away: int | None = None
    period: int | None = None  # 1-3, 4 = overtime
    clock_s: float | None = None  # seconds remaining

    @property
    def ok(self) -> bool:
        return self.clock_s is not None and self.home is not None and self.away is not None


def _has_digit(s: str) -> bool:
    return any(c.isdigit() for c in s)


def _find_clock(text: str) -> tuple[float, tuple[int, int]] | None:
    for m in _CLOCK_RE.finditer(text):
        if not _has_digit(m.group(0)):
            continue
        mins = int(m.group(1).translate(_DIGIT_MAP))
        sec = int(m.group(2).translate(_DIGIT_MAP))
        if sec < 60:
            return mins * 60 + sec, m.span()
    for m in _TENTHS_RE.finditer(text):
        if not _has_digit(m.group(0)):
            continue
        sec = int(m.group(1).translate(_DIGIT_MAP))
        if sec < 60:
            return sec + int(m.group(2)) / 10, m.span()
    return None


def _cut(text: str, span: tuple[int, int]) -> str:
    return text[: span[0]] + " " + text[span[1]:]


def _find_period(text: str) -> tuple[int, tuple[int, int]] | None:
    for rx, fixed in _PERIOD_RES:
        m = rx.search(text)
        if m:
            return (fixed if fixed is not None else int(m.group(1))), m.span()
    return None


def parse_scorebar(tokens: list[Token]) -> ScoreRead | None:
    """Parse one frame's OCR tokens; None when nothing was recognised."""
    toks = sorted(((t, float(x), float(c)) for t, x, c in tokens), key=lambda t: t[1])
    texts = [t[0] for t in toks]
    read = ScoreRead()

    for i, text in enumerate(texts):  # clock: per token first
        found = _find_clock(text)
        if found:
            read.clock_s = found[0]
            texts[i] = _cut(text, found[1])
            break

    for i, text in enumerate(texts):  # period words
        found = _find_period(text)
        if found:
            read.period = found[0]
            texts[i] = _cut(text, found[1])
            break
    else:
        _lone_period(read, texts, toks)

    nums: list[int] = []
    for text in texts:
        nums.extend(int(n) for n in _INT_RE.findall(text) if int(n) <= 30)
    if len(nums) >= 1:
        read.home = nums[0]
    if len(nums) >= 2:
        read.away = nums[1]

    if read.home is None and read.away is None and read.period is None and read.clock_s is None:
        return None
    return read


def _lone_period(read: ScoreRead, texts: list[str], toks: list[Token]) -> None:
    """A standalone digit 1-3 next to a bare period word ('ПЕР', 'PERIOD') is the period."""
    words = [i for i, t in enumerate(texts) if _PERIOD_WORD_RE.search(t)]
    if not words:
        return
    cands = [i for i, t in enumerate(texts) if t.strip() in {"1", "2", "3"}]
    if not cands:
        return
    best = min(((abs(toks[i][1] - toks[w][1]), i, w) for i in cands for w in words))
    read.period = int(texts[best[1]].strip())
    texts[best[1]] = ""


def parse_hms(s: str) -> int:
    h, m, sec = (int(p) for p in s.strip().split(":"))
    return h * 3600 + m * 60 + sec


def fmt_hms(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def clock_consistency(reads: list[tuple[int, ScoreRead]], step_s: float = 2) -> dict[str, float | int]:
    """Check consecutive both-have-a-clock pairs against the real time gap.

    Same period (or unknown): consistent if 0 <= prev - next <= gap + 1 (gap = step_s * frame
    distance). ``jumps`` = clock dropped more than gap + 1 (cut or misread); ``increases`` =
    clock went up. A period increase is consistent; a period decrease is not.
    ``consistent_pct`` is NaN when there are no pairs.
    """
    pairs = good = jumps = increases = 0
    for (i, a), (j, b) in zip(reads, reads[1:]):
        if a is None or b is None or a.clock_s is None or b.clock_s is None:
            continue
        pairs += 1
        if a.period is not None and b.period is not None and a.period != b.period:
            good += b.period > a.period
            continue
        drop = a.clock_s - b.clock_s
        if drop < 0:
            increases += 1
        elif drop > step_s * (j - i) + 1:
            jumps += 1
        else:
            good += 1
    pct = 100 * good / pairs if pairs else float("nan")
    return {"consistent_pct": pct, "pairs": pairs, "jumps": jumps, "increases": increases}


def _is_plus_one(old: tuple[int, int], new: tuple[int, int]) -> bool:
    d = (new[0] - old[0], new[1] - old[1])
    return d in ((1, 0), (0, 1))


def score_changes(
    reads: list[tuple[int, ScoreRead]], min_repeat: int = 3, rebaseline_reads: int = 10
) -> tuple[list[tuple[int, tuple[int, int]]], int, list[tuple[int, tuple[int, int]]]]:
    """Return (changes, rejected_runs, rebaselines).

    The first confirmed score is the baseline, not a change. Reads without both scores are
    skipped. A score is confirmed after ``min_repeat`` consecutive scored reads; the first
    frame of the run is reported. A confirmed score is accepted only if it is exactly +1 on
    one side of the baseline; otherwise it counts as a rejected run and the baseline stays,
    unless the rejected score is held for ``rebaseline_reads`` reads: then it becomes the
    new baseline (not a goal) and is listed in ``rebaselines`` as (first frame, score).
    """
    out: list[tuple[int, tuple[int, int]]] = []
    rebaselines: list[tuple[int, tuple[int, int]]] = []
    rejected = 0
    baseline: tuple[int, int] | None = None
    run: tuple[int, int] | None = None
    run_start = count = 0
    for idx, r in reads:
        if r is None or r.home is None or r.away is None:
            continue
        score = (r.home, r.away)
        if score == run:
            count += 1
        else:
            run, run_start, count = score, idx, 1
        if score == baseline:
            continue
        if count == min_repeat:  # evaluate each run once, when it first gets confirmed
            if baseline is None:
                baseline = score
            elif _is_plus_one(baseline, score):
                out.append((run_start, score))
                baseline = score
            else:
                rejected += 1
        if count == rebaseline_reads and baseline is not None and score != baseline:
            baseline = score
            rebaselines.append((run_start, score))
    return out, rejected, rebaselines


def match_goals(
    detected_times_s: list[float],
    known_times_s: list[float],
    window: tuple[float, float],
    early_s: float = 4,
    late_s: float = 40,
) -> dict[str, int]:
    """Greedy one-to-one matching; detected - known must be in [-early_s, +late_s].

    The bar updates after the goal, hence the asymmetric window. Known goals outside
    ``window`` are ignored.
    """
    known = sorted(t for t in known_times_s if window[0] <= t <= window[1])
    free = sorted(detected_times_s)
    matched = 0
    for k in known:
        near = [d for d in free if -early_s <= d - k <= late_s]
        if near:
            free.remove(min(near, key=lambda d: abs(d - k)))
            matched += 1
    return {
        "known_in_window": len(known),
        "matched": matched,
        "misses": len(known) - matched,
        "false_positives": len(free),
    }
