"""One command from a screen recording to the final demo video.

  python run_demo.py "path/to/recording.mp4"                    find kickoff + first live stretch
  python run_demo.py "path/to/recording.mp4" --start 120 --dur 20
  python run_demo.py "path/to/recording.mp4" --kickoff 41.0     if the clock never shows 00:00

Steps:
  1. Register the video under a match id (a file from Final Recordings keeps its M01..M20 id).
  2. Kickoff frames for the team colours: the last two 00:00 clock readings in the first
     4 minutes (or --kickoff), saved to dataset/kickoff_frames/ unless already there.
  3. Stretch: --start/--dur, or the first window after kickoff that is >= 90 % live play.
  4. roles/run_roles.py live -> roles/pitch.py -> roles/shape.py -> roles/demo.py
Output: roles/out/<id>_live<start>_demo.mp4
"""
import argparse
import csv
import hashlib
import subprocess
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "roles"), str(ROOT / "homography")]
import clock  # noqa: E402

KICK = ROOT / "dataset" / "kickoff_frames"
OUT = ROOT / "roles" / "out"
FRAME = (2400, 1080)          # the HUD tests (clock, scoreboard) use fixed pixel boxes at this size
KICK_SCAN_S = 240             # kickoff is searched for in the first 4 minutes
WINDOW_SCAN_S = 600           # live stretch is searched for in the 10 minutes after kickoff
LIVE_SHARE = 0.9


def match_id(video):
    """Existing M-id for a Final Recordings file, else X + 6 hex of the path (no '_': ids are split on it)."""
    with open(ROOT / "dataset" / "splits.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["file"] == video.name and video.parent.name == "Final Recordings":
                return r["match_id"]
    return "X" + hashlib.sha1(str(video).lower().encode()).hexdigest()[:6]


def register(mid, video):
    try:
        clock.video_path(mid)
        return
    except KeyError:
        pass
    new = not clock.EXTRA_VIDEOS.exists()
    clock.EXTRA_VIDEOS.parent.mkdir(parents=True, exist_ok=True)
    with open(clock.EXTRA_VIDEOS, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["match_id", "path"])
        w.writerow([mid, str(video)])


def samples(video, t0, t1, step):
    """(t, frame at 2400x1080) every `step` s of video time in [t0, t1]."""
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    nxt = t0
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t > t1:
            break
        if t + 1e-6 >= nxt:
            ok, img = cap.retrieve()
            if ok:
                yield t, img if img.shape[1::-1] == FRAME else cv2.resize(img, FRAME)
            while nxt <= t + 1e-6:
                nxt += step
    cap.release()


def kickoff_times(readings):
    """[(t, clock minutes or None)] -> the last two times the clock read 00:00, or []."""
    zero = [t for t, m in readings if m == 0]
    return zero[-2:]


def pick_window(live, dur, share=LIVE_SHARE):
    """[(t, is_live)] at a fixed step -> first t where the next `dur` s are >= share live, or None."""
    for i, (t, ok) in enumerate(live):
        if live[-1][0] < t + dur:
            return None                   # not enough samples yet to judge this start
        win = [o for u, o in live[i:] if u <= t + dur]
        if ok and sum(win) >= share * len(win):
            return t
    return None


def find_kickoff(video):
    print("finding kickoff (clock at 00:00)...")
    return kickoff_times([(t, clock.read(img)) for t, img in samples(video, 0, KICK_SCAN_S, 0.5)])


def save_kickoff(mid, video, times):
    KICK.mkdir(parents=True, exist_ok=True)
    for t in times:
        img = next((im for _, im in samples(video, t, t + 1, 1)), None)
        if img is not None:
            cv2.imwrite(str(KICK / f"{mid}_kickoff_{t:05.1f}s.jpg"), img)
    print(f"kickoff frames saved at {', '.join(f'{t:.1f}' for t in times)} s")


def find_window(video, after, dur):
    from sample_check_frames import is_live
    print(f"finding {dur:g} s of live play after {after:.1f} s...")
    live = []
    for t, img in samples(video, after, after + WINDOW_SCAN_S, 1.0):
        live.append((t, bool(is_live(img))))
        if live[-1][0] - live[0][0] >= dur:
            s = pick_window(live, dur)
            if s is not None:
                return s
    return None


def run(*args):
    print("\n>", "python", " ".join(args))
    if subprocess.run([sys.executable, *args], cwd=ROOT).returncode != 0:
        sys.exit(f"step failed: {' '.join(args)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--start", type=float, help="stretch start, s (default: first live stretch after kickoff)")
    ap.add_argument("--dur", type=float, default=20.0, help="stretch length, s (default 20)")
    ap.add_argument("--kickoff", type=float, help="video time of the first-half kickoff, s")
    ap.add_argument("--force", action="store_true", help="overwrite an existing demo for this stretch")
    a = ap.parse_args()

    video = Path(a.video).resolve()
    if not video.exists():
        sys.exit(f"no such file: {video}")
    cap = cv2.VideoCapture(str(video))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if (w, h) == (0, 0):
        sys.exit(f"cannot read video: {video}")
    if (w, h) != FRAME:
        print(f"warning: video is {w}x{h}; the pipeline was built on {FRAME[0]}x{FRAME[1]} recordings "
              "and its live-play and homography steps may fail on other sizes")

    mid = match_id(video)
    register(mid, video)
    print(f"match id {mid} -> {video}")

    saved = sorted(float(p.stem.split("_kickoff_")[1].rstrip("s")) for p in KICK.glob(f"{mid}_kickoff_*.jpg"))
    if a.kickoff is not None:
        times = [a.kickoff, a.kickoff + 0.5]
    elif saved:
        times = saved
        print(f"kickoff frames for {mid} already saved at {', '.join(f'{t:.1f}' for t in saved)} s")
    else:
        times = find_kickoff(video)
    if not times:
        sys.exit("no 00:00 clock in the first 4 minutes: pass --kickoff <seconds> "
                 "(a moment before kickoff with both teams in their halves)")
    if times != saved:
        save_kickoff(mid, video, times)

    start = a.start
    if start is None:
        start = find_window(video, times[-1], a.dur)
        if start is None:
            sys.exit(f"no {a.dur:g} s stretch of live play found: pass --start <seconds>")
    start = round(start, 1)
    stem = f"{mid}_live{start:g}"
    demo = OUT / f"{stem}_demo.mp4"
    if demo.exists() and not a.force:
        sys.exit(f"{demo.relative_to(ROOT)} already exists: pass --force to rebuild it")
    print(f"stretch {start:g}-{start + a.dur:g} s")

    s, d = f"{start:g}", f"{a.dur:g}"
    t_run = time.time()
    run("roles/run_roles.py", "live", mid, s, d)
    out_csv = OUT / f"{stem}.csv"
    if not out_csv.exists() or out_csv.stat().st_mtime < t_run:   # run_roles skips quietly when unseeded
        sys.exit("team colours could not be seeded from the kickoff frames: "
                 "pass --kickoff <seconds> at a moment with both teams in their own halves")
    run("roles/pitch.py", mid, s, d)
    run("roles/shape.py", mid, s)
    run("roles/demo.py", mid, s, d)
    print(f"\ndone: {demo.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
