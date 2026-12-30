"""Free test of the adwin_archive_v2 code: forces ONE ADWIN alarm, at the first game from game 5 on
that produces at least one prediction error (a game with no error cannot raise an alarm).

Usage, from Jericho/:
    python ../TextWorld/test_archive.py

Expected: one [ARCHIVE v2] line (game 5 or a bit later) with the change point, the games after it,
the error of each regime and the regime chosen (the one with the lowest error). Then:
- new regime chosen (1): retrieval only uses the games from the change point on;
- old regime kept (0): retrieval still uses all the games.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Jericho"))
sys.argv = sys.argv[:1] + ["--tw_schedule", "A:5,B:5", "--fix_known_bugs", "--memory_strategy", "adwin_archive_v2"]

import river.drift  # noqa: E402  (must stay after sys.path.insert)


class StubADWIN:
    """Stands in for ADWIN: raises ONE alarm on the first error it receives from game 5 on."""
    def __init__(self, *args, **kwargs):
        self.drift_detected = False
        self.armed = False      # set to True by the test from game 5 on
        self.fired = False

    def update(self, x):
        self.drift_detected = self.armed and not self.fired
        if self.drift_detected:
            self.fired = True


river.drift.ADWIN = StubADWIN

import src.jitrl_agent as ja  # noqa: E402  (must stay after sys.path.insert)

_original_end_episode = ja.JitRLAgent.end_episode


def end_episode_with_forced_alarm(self, state, score):
    # current_episode_number is incremented inside end_episode, so +1 = the game being stored
    self.adwin.armed = (self.cross_mem.current_episode_number + 1 >= 5)
    return _original_end_episode(self, state, score)


ja.JitRLAgent.end_episode = end_episode_with_forced_alarm

__file__ = str(Path(__file__).resolve().parent / "fake_run.py")
exec(open(__file__).read())