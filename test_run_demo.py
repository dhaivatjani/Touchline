"""Self-check: python test_run_demo.py"""
from pathlib import Path

import run_demo as D

# kickoff: last two 00:00 readings, ignoring menus (None) and later clock values
assert D.kickoff_times([(0, None), (40.0, 0.0), (40.5, 0.0), (41.0, 0.0), (41.5, 0.1)]) == [40.5, 41.0]
assert D.kickoff_times([(0, None), (10, 3.2)]) == []

# live window: first start whose next `dur` s are >= 90 % live
live = [(t, t not in (3, 4)) for t in range(0, 40)]
assert D.pick_window(live, 10) == 5                       # 3 and 4 are replays
assert D.pick_window(live[:12], 10) is None                # 5..15 not sampled yet
assert D.pick_window([(t, t % 3 != 0) for t in range(30)], 10) is None   # only 2/3 live

# ids: Final Recordings files keep their M-id; others get X + hash without "_"
assert D.match_id(D.ROOT / "Screen Recordings" / "Final Recordings" / "13.mp4") == "M13"
x = D.match_id(Path("C:/somewhere/new_match.mp4"))
assert x.startswith("X") and "_" not in x and len(x) == 7
print("ok")
