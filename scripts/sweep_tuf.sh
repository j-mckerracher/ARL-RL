#!/usr/bin/env bash
set -euo pipefail

# Sweep target update frequency runs. Appends results to sweep_results_tuf.csv in RL_SAVE_PATH.
# Usage: bash scripts/sweep_tuf.sh [--res 32|64]

# --- Common settings ---
# Defaults can be overridden by pre-set env vars
: "${RL_SAVE_PATH:=/depot/sbagchi/data/josh/RL/FindAndDefeatZerglings/results_split_advanced}"
: "${RL_LOG_DIR:=/depot/sbagchi/data/josh/RL/FindAndDefeatZerglings/logs}"
: "${SC2PATH:=/home/jmckerra/StarCraftII}"
: "${PYTORCH_CUDA_ALLOC_CONF:=expandable_segments:True}"
: "${RES:=32}"   # default to 32 unless overridden via --res or env

export RL_SAVE_PATH RL_LOG_DIR SC2PATH PYTORCH_CUDA_ALLOC_CONF

# Optional --res flag
if [[ "${1:-}" == "--res" && -n "${2:-}" ]]; then
  RES="$2"; shift 2
fi

# Training constants
export RL_NUM_EPISODES=1200
export RL_BATCH_SIZE=8
export RL_SCREEN_RES="$RES"
export RL_MINIMAP_RES="$RES"
export RL_REPLAY_MEMORY_SIZE=50000
export RL_EPS_START=0.90
export RL_EPS_END=0.05
: "${RL_LEARNING_RATE:=0.00005}"   # Fixed from Sweep A decision; can be overridden externally
export RL_LEARNING_RATE
: "${RL_EPS_DECAY:=20000}"        # Fixed from Sweep B decision; can be overridden externally
export RL_EPS_DECAY
export RL_STEP_MUL=8
export RL_SEED=4

echo "[CFG] SAVE_PATH=$RL_SAVE_PATH LOG_DIR=$RL_LOG_DIR RES=$RES LR=$RL_LEARNING_RATE EPS_DECAY=$RL_EPS_DECAY TUF (varies)"

CSV="$RL_SAVE_PATH/sweep_results_tuf.csv"
if [[ ! -f "$CSV" ]]; then
  echo "timestamp_utc,run_id,lr,eps_decay,target_update,win_rate,avg_reward,artifacts_path" > "$CSV"
fi

vals=(50 100 200)

for tuf in "${vals[@]}"; do
  export RL_TARGET_UPDATE_FREQ="$tuf"
  export RL_RUN_ID="$(date -u +%Y%m%d_%H%M%S)_sweepC_tuf_${tuf}"
  run_dir="$RL_SAVE_PATH/$RL_RUN_ID"
  mkdir -p "$run_dir"

  echo "[INFO] Starting TARGET_UPDATE_FREQ=$tuf -> $RL_RUN_ID (RES=$RES)"
  python -u training_split.py 2>&1 | tee "$run_dir/train.log"

  python - "$CSV" "$RL_RUN_ID" "$RL_LEARNING_RATE" "$RL_EPS_DECAY" "$tuf" "$run_dir" <<'PY'
import json, os, sys, datetime
csv_path, run_id, lr, eps_decay, tuf, run_dir = sys.argv[1:]
res_path = os.path.join(run_dir, 'eval', 'test_results.json')
now = datetime.datetime.utcnow().isoformat() + 'Z'
win_rate = avg_reward = ''
try:
    with open(res_path) as f:
        data = json.load(f)
    win_rate = data.get('win_rate', '')
    avg_reward = data.get('avg_reward', '')
except Exception as e:
    pass
with open(csv_path, 'a') as f:
    f.write(f"{now},{run_id},{lr},{eps_decay},{tuf},{win_rate},{avg_reward},{run_dir}\n")
PY

echo "[INFO] Completed $RL_RUN_ID";

done
