"""Finds the race kit (maccready_race package). Set MACCREADY_KIT to the unpacked kit folder, or run from inside it."""
import os
import sys
from pathlib import Path

for _p in (os.environ.get("MACCREADY_KIT"), os.getcwd(), Path(__file__).resolve().parents[2] / "maccready_race_kit_0.5.0"):
    if _p and (Path(_p) / "maccready_race").is_dir():
        sys.path.insert(0, str(_p))
        break
else:
    raise SystemExit("race kit not found: set MACCREADY_KIT to the folder that contains maccready_race/")

from maccready_race.v05 import MacCreadyRaceV05Env  # noqa: E402

VAL = range(2_000_000, 2_001_000)      # validation courses: used for every choice we made
SELF_CHECK = range(0, 1000)            # README: self-check only, used for reporting, never for tuning
