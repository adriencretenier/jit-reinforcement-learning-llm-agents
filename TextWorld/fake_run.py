"""Free run of the REAL JitRL agent on TextWorld, with the fake LLM (no API key, no cost).

Usage, from Jericho/:
    python ../TextWorld/fake_run.py --tw_schedule "A:3,B:2" --memory_strategy window --window_size 2

Any option of main.py works. The output folder is chosen automatically and wiped first,
so each fake run starts with an empty memory.
"""
import shutil
import sys
from collections import Counter
from pathlib import Path

JERICHO = Path(__file__).resolve().parents[1] / "Jericho"
sys.path.insert(0, str(JERICHO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import main
import fake_llm
from src.evaluation import GameEvaluator
from src.cross_episode_memory import CrossEpisodeMemory

# Spy on retrieval: for each call, note the current episode and the episodes the memories come from
RETRIEVALS = []
_original_retrieve = CrossEpisodeMemory.retrieve_similar_with_vector
def _spy_retrieve(self, *args, **kwargs):
    results = _original_retrieve(self, *args, **kwargs)
    used = sorted({r[2]["episode_number"] for r in results})
    RETRIEVALS.append((self.current_episode_number, used))
    return results
CrossEpisodeMemory.retrieve_similar_with_vector = _spy_retrieve

if __name__ == "__main__":
    out = JERICHO / "output" / "fake_run"
    shutil.rmtree(out, ignore_errors=True)                      # always start from an empty memory
    sys.argv = [sys.argv[0], "--game_name", "vault", "--env_step_limit", "8",
                "--output_path", str(out)] + sys.argv[1:]
    args = main.parse_args()

    fake_llm.install(seed=args.seed or 0)
    ev = GameEvaluator(args)
    summary = ev.run_evaluation()

    # --- Check what retrieval could see, game by game ---
    print("\n=== FAKE RUN CHECK ===")
    print("strategy:", args.memory_strategy, "| window_size:", args.window_size)
    print("scores:", summary["individual_scores"])
    seen = {}
    for stored, used in RETRIEVALS:
        seen.setdefault(stored, set()).update(used)
    for stored in sorted(seen):
        print(f"game {stored + 1}: {stored} games in memory, memories retrieved from episodes {sorted(seen[stored])}")