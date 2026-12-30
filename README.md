# Just-In-Time Reinforcement Learning — Reproduction & Extension

> 🚧 **Work in progress** — final report and code due **January 2027**.

Reproduction and extension of **"Just-In-Time Reinforcement Learning: Continual Learning in LLM Agents Without Gradient Updates"** (Li et al., ICML 2026), carried out as the research project of the *Data Stream Processing* course (MSc Data Science, École Polytechnique).

- 📄 Paper: [ICML 2026 poster](https://icml.cc/virtual/2026/poster/61517)
- 💻 Original code: [liushiliushi/JitRL](https://github.com/liushiliushi/JitRL), commit `143d221` (MIT license)

## The paper in one paragraph

JitRL lets a deployed LLM agent keep improving **without any gradient update**. The agent stores past trajectories in a non-parametric memory, retrieves the relevant ones at decision time to estimate action advantages, and uses these estimates to re-weight the LLM's output logits. This update is the closed-form solution of a KL-constrained policy-optimization objective.

## Project goals

1. **Reproduce** the paper's experiments with the released code and compare our results with the reported ones on the same benchmarks.
2. **Analyse** 1–2 limitations of the method from a streaming / online-learning perspective.
3. **Extend** the method with a proposed fix for one of them, and evaluate it.

## Status

- [x] Paper study
- [ ] Reproduction of the main results
- [ ] Limitations & proposed extension
- [ ] Final report (PDF)

## Repository structure

```
├── Jericho/
│   ├── main.py                 # entry point: one run = one method on one game
│   ├── plot_curves.py          # score table and learning curves
│   ├── corrections_bloc0.py    # our fixes to the authors' code (already applied)
│   ├── src/                    # agents (JitRL, AWM), memory, environment, LLM calls
│   ├── jericho-games/          # game files, provided by the authors
│   ├── output/, logs/          # raw results, not committed
│   └── figures/                # curves and scores per game
├── TextWorld/                  # extension: drift game, wrapper, tests, launch and analysis scripts
└── requirements.txt
```

## Installation

Python 3.11, on Linux or WSL. Jericho is compiled during installation, so `make` and a C compiler are needed.

```bash
sudo apt install -y build-essential        # Linux / WSL
conda create -n jitrl python=3.11 -y
conda activate jitrl
pip install -r requirements.txt
```

**On macOS**, run `xcode-select --install` instead of the `apt` line. Jericho mainly targets Linux: if it does not compile, use Docker, from the root of the repository:

```bash
docker run -it --rm -v "$PWD":/app -w /app python:3.11 bash
pip install -r requirements.txt            # inside the container
```

Check the installation. This is free and needs no API key:

```bash
cd Jericho
python -c "from jericho import FrotzEnv; e = FrotzEnv('jericho-games/zork1.z5'); print(e.reset()[0]); print(e.get_valid_actions())"
```

It must print the beginning of Zork ("West of House") and a list of actions.

### API key

All model calls go through [OpenRouter](https://openrouter.ai), which is a paid service. Create the file `Jericho/.env`:

```
OPENAI_API_KEY=your_openrouter_key
```

The name is misleading, but the code expects the OpenRouter key there. No OpenAI key is needed. **Never commit this file**, and set a credit limit on the key.

## Running the experiments

From the `Jericho/` folder. Start with a short test, which costs about one cent:

```bash
mkdir -p logs
python -u main.py --game_name zork1 --agent_type jitrl \
  --llm_model qwen/qwen3-32b --eval_llm_model qwen/qwen3-32b \
  --eval_runs 2 --env_step_limit 10 --output_path output/test_zork1
```

Then the three methods for one game (`library`, `zork1` or `zork3`):

```bash
GAME=zork1
COMMON="--game_name $GAME --llm_model qwen/qwen3-32b --eval_llm_model qwen/qwen3-32b --evolution_llm_model qwen/qwen3-32b --eval_runs 50 --env_step_limit 60 --seed 0"

nohup python -u main.py --agent_type jitrl $COMMON --output_path output/${GAME}_jitrl > logs/${GAME}_jitrl.txt 2>&1 &
nohup python -u main.py --agent_type jitrl --no-enable_cross_mem $COMMON --output_path output/${GAME}_static > logs/${GAME}_static.txt 2>&1 &
nohup python -u main.py --agent_type awm $COMMON --output_path output/${GAME}_awm > logs/${GAME}_awm.txt 2>&1 &
```

On Library, the three runs together took about 11 hours and 4 USD.

- **Never start the same run twice in the same `--output_path`**: JitRL would reload the previous memory and the scores would be wrong.
- Do not change the code or install packages while runs are in progress.

Check progress, then draw the curves once the runs are finished:

```bash
grep "finished. Score" logs/${GAME}_*.txt
grep -cE "^\[(TIMEOUT|EMPTY_RESPONSE)\]" logs/${GAME}_*.txt
python plot_curves.py $GAME
```

## Extension: JitRL under concept drift

A TextWorld game whose winning rule changes during a run, and three memory strategies that let JitRL forget. Files are in `TextWorld/`; the strategies are in `Jericho/src/` (`cross_episode_memory.py`, `jitrl_agent.py`).

**The game.** Three chests, two cabinets, a vault. Version A: key in the blue chest, red chest is a trap. Version B: the two are swapped. Everything else is identical. The compiled games (`vault_A.z8`, `vault_B.z8`) are committed; to rebuild them:

```bash
cd TextWorld && python vault_game.py && cd ..
```

**Free checks** (fake LLM, no API key, from `Jericho/`):

```bash
cd Jericho
python ../TextWorld/fake_run.py --tw_schedule "A:3" --fix_known_bugs   # agent + memory
python ../TextWorld/test_archive.py                                     # forced alarm, archive strategy
```

**New options of `main.py`:**

| Option | Values |
|---|---|
| `--tw_schedule` | game sequence, e.g. `"A:15,B:15,A:15"` (switches to TextWorld) |
| `--memory_strategy` | `none` (original), `window`, `adwin_reset`, `adwin_archive_v2` (ours) |
| `--window_size` | episodes kept by `window` (default 5) |
| `--adwin_delta` | ADWIN confidence (default 0.002) |
| `--fix_known_bugs` | applies our 5 fixes to the authors' code (off = original behaviour) |

**Experiment** (4 strategies × 5 seeds = 20 runs, about 2 h in parallel, from `Jericho/`):

```bash
zsh ../TextWorld/launch_drift.sh 1       # original + window
zsh ../TextWorld/launch_drift.sh 2       # adwin_reset + adwin_archive_v2
python ../TextWorld/live_dashboard.py    # optional: live progress, Ctrl+C to quit
```

`launch_drift.sh` is for macOS (it uses `caffeinate`); on Linux, remove `caffeinate -is` from the script.

**Analysis** (once the 20 runs are finished):

```bash
python ../TextWorld/parse_results.py     # logs/drift_*.txt -> TextWorld/results/games.csv
python ../TextWorld/plot_results.py      # figures -> TextWorld/results/fig_*.png
```

The table and figures used in the report are committed in `TextWorld/results/`.

## Settings

| Setting | Value |
|---|---|
| LLM (agent, step evaluator, AWM workflows) | Qwen3-32B, reasoning mode off |
| Embeddings | `text-embedding-ada-002` |
| Episodes per run / steps per episode | 50 / 60 |
| Seed | `--seed 0`; the game itself uses its fixed walkthrough seed (Jericho 3.3.1) |
| Other hyperparameters | as in Table 10 of the paper |

The seed controls our code, but LLM answers are not fully deterministic: scores can vary slightly between runs.

We use Qwen3-32B because the paper's main model, Gemini 2.5 Flash, is no longer available.

**Methods.** *JitRL* is the full agent. *Static* is the same agent with its memory switched off. *AWM* is the authors' implementation, to which we added the list of valid actions that JitRL already receives.

## Results so far

Average score over 50 episodes. Two values = two independent runs.

| Method | Library | Zork 1 | Zork 3 |
|---|---|---|---|
| Static | 15.7 / 16.2 | 7.4 | 1.70 / 1.80 |
| AWM | 11.2 / 3.6 | 0.0 / 1.5 | 2.00 / 0.06 |
| **JitRL** | **22.0 / 20.1** | **15.8** | **1.16 / 1.08** |
| *JitRL in the paper (Qwen3-32B)* | *20.8* | *42.1* | *2.3* |

JitRL matches the paper on Library. On Zork 1 it gets twice the score of Static, but stays far below the paper. On Zork 3 it is below Static.

### Zork 3 without the exploration bonus

On Zork 3, JitRL often drops or turns off its lamp and dies in the dark. We tested it without the exploration bonus (`--exploration_alpha 0` instead of 5), with all other settings unchanged:

| Zork 3 | Run 1 | Run 2 | Average |
|---|---|---|---|
| Static | 1.70 | 1.80 | 1.75 |
| JitRL (bonus = 5) | 1.16 | 1.08 | 1.12 |
| **JitRL without the bonus** | **1.46** | **1.84** | **1.65** |

To run it, add `--exploration_alpha 0` to the JitRL command and use another `--output_path`, such as `output/zork3_jitrl_alpha0`.

## Author

Antoine Chosson, Jad El Azzi, Adrien Créténier — MSc Data Science, École Polytechnique
