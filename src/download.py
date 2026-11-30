"""Download every video in footage/sources.csv to footage/raw/<id>.mp4 with yt-dlp.

Usage: python3 src/download.py [id ...]

- Skips files that already exist.
- On failure, runs `brew upgrade yt-dlp` once per run and retries; if it still
  fails, logs the error and moves on to the next row.
- Before each download (unless the file exists) asks `yt-dlp --print filesize_approx`
  for the size and requires free space >= MIN_FREE_GB + that size (FALLBACK_SIZE_GB
  if the estimate is missing or the call fails). If not, it stops the run.
- If yt-dlp or brew is not installed (OSError), the attempt counts as failed for that row.
- Output is remuxed to mp4.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys

from common import RAW_DIR, ROOT, load_sources, raw_path

FORMAT = "bv*[height<=1080]+ba/b[height<=1080]"
MIN_FREE_GB = 5
FALLBACK_SIZE_GB = 3.0  # used when yt-dlp gives no size estimate
LOG_FILE = ROOT / "footage" / "download.log"

log = logging.getLogger("download")
_upgraded = False


def run_cmd(cmd: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    """subprocess.run that turns a missing/unrunnable program into a failed result."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        log.error("cannot run %s: %s", cmd[0], e)
        return subprocess.CompletedProcess(cmd, 127, "", f"{cmd[0]}: {e}")


def parse_size_gb(output: str) -> float | None:
    """Parse yt-dlp's `--print filesize_approx` output (bytes, or "NA") into GB."""
    for line in output.splitlines():
        try:
            size = float(line.strip())
        except ValueError:
            continue
        if size > 0:
            return size / 1e9
    return None


def has_space(free_gb: float, est_gb: float | None) -> bool:
    need = MIN_FREE_GB + (FALLBACK_SIZE_GB if est_gb is None else est_gb)
    return free_gb >= need


def estimate_size_gb(url: str) -> float | None:
    r = run_cmd(["yt-dlp", "--print", "filesize_approx", "-f", FORMAT, "--no-playlist", url], timeout=120)
    return parse_size_gb(r.stdout) if r.returncode == 0 else None


def yt_dlp(url: str, out: str) -> subprocess.CompletedProcess:
    cmd = [
        "yt-dlp",
        "-f", FORMAT,
        "--merge-output-format", "mp4",
        "--remux-video", "mp4",
        "--no-playlist",
        "--no-progress",
        "-o", out,
        url,
    ]
    log.info("run: %s", " ".join(cmd))
    return run_cmd(cmd)


def upgrade_yt_dlp() -> None:
    global _upgraded
    if _upgraded:
        return
    _upgraded = True
    log.info("upgrading yt-dlp (brew upgrade yt-dlp)")
    r = run_cmd(["brew", "upgrade", "yt-dlp"])
    log.info("brew exit %s: %s", r.returncode, (r.stdout + r.stderr).strip()[-500:])


def download(row: dict[str, str]) -> bool:
    vid, url = row["id"], row["url"]
    dest = raw_path(vid)
    if dest.exists():
        log.info("%s: exists, skipping (%s)", vid, dest.relative_to(ROOT))
        return True

    out_tmpl = str(RAW_DIR / f"{vid}.%(ext)s")
    for attempt in (1, 2):
        r = yt_dlp(url, out_tmpl)
        if r.returncode == 0 and dest.exists():
            log.info("%s: ok -> %s (%.1f MB)", vid, dest.relative_to(ROOT), dest.stat().st_size / 1e6)
            return True
        err = (r.stderr or r.stdout).strip().splitlines()
        log.warning("%s: attempt %d failed (exit %s): %s", vid, attempt, r.returncode,
                    " | ".join(err[-5:]) or "no output file")
        if attempt == 1:
            upgrade_yt_dlp()
    log.error("%s: giving up on %s", vid, url)
    return False


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_FILE)],
    )
    failed = []
    for row in load_sources(sys.argv[1:]):
        if not raw_path(row["id"]).exists():
            est_gb = estimate_size_gb(row["url"])
            free_gb = shutil.disk_usage(RAW_DIR).free / 1e9
            if not has_space(free_gb, est_gb):
                log.error("only %.1f GB free, need %d GB + %s GB estimate; stopping before %s",
                          free_gb, MIN_FREE_GB, "?" if est_gb is None else f"{est_gb:.1f}", row["id"])
                failed.append(row["id"])
                break
        if not download(row):
            failed.append(row["id"])
    if failed:
        log.error("failed: %s", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
