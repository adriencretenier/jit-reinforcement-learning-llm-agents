"""Free test of the adwin_archive code: forces an ADWIN alarm at the end of game 5.

Usage, from Jericho/:
    python ../TextWorld/test_archive.py

Expected: an [ARCHIVE] line after game 5, then retrieval from game 6 only uses
episodes 5, 6, ... (the new regime), not episodes 1-4.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Jericho"))
sys.argv = sys.argv[:1] + ["--tw_schedule", "A:4,B:4", "--fix_known_bugs", "--memory_strategy", "adwin_archive"]

import river.drift


class StubADWIN:
    """Stands in for ADWIN: never decides on its own, the test sets drift_detected."""
    def __init__(self, *args, **kwargs):
        self.drift_detected = False

    def update(self, x):
        pass


river.drift.ADWIN = StubADWIN

import src.jitrl_agent as ja

_original_end_episode = ja.JitRLAgent.end_episode


def end_episode_with_forced_alarm(self, state, score):
    # current_episode_number is incremented inside end_episode, so +1 = the game being stored
    self.adwin.drift_detected = (self.cross_mem.current_episode_number + 1 == 5)
    return _original_end_episode(self, state, score)


ja.JitRLAgent.end_episode = end_episode_with_forced_alarm

__file__ = str(Path(__file__).resolve().parent / "fake_run.py")
exec(open(__file__).read())