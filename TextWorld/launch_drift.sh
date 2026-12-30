#!/bin/zsh
# Bloc 2, drift experiment: launch 10 runs in parallel (one batch).
# Usage, from Jericho/:   zsh ../TextWorld/launch_drift.sh 1    (batch 1: none + window)
#                         zsh ../TextWorld/launch_drift.sh 2    (batch 2: adwin_reset + adwin_archive_v2)

if [[ "$1" == "1" ]]; then
  STRATEGIES=(none window)
elif [[ "$1" == "2" ]]; then
  STRATEGIES=(adwin_reset adwin_archive_v2)
else
  echo "Usage: zsh ../TextWorld/launch_drift.sh 1|2"; exit 1
fi

mkdir -p logs
stty -tostop 2>/dev/null
echo "commit: $(git rev-parse --short HEAD) | start: $(date)" >> logs/launch_history.txt

for strat in $STRATEGIES; do
  for seed in 3 4 5 6 7; do
    name="drift_${strat}_seed${seed}"
    echo "launching $name"
    caffeinate -is python -u main.py \
      --game_name vault \
      --tw_schedule "A:15,B:15,A:15" \
      --env_step_limit 18 \
      --seed $seed \
      --memory_strategy $strat \
      --fix_known_bugs \
      --llm_model qwen/qwen3-32b \
      --eval_llm_model qwen/qwen3-32b \
      --evolution_llm_model qwen/qwen3-32b \
      --llm_reasoning off \
      --exploration_alpha 5 \
      --output_path output/$name \
      < /dev/null > logs/$name.txt 2>&1 &
    sleep 2
  done
done

echo "batch $1 launched. Progress: grep -c 'Game file' logs/drift_*.txt"