#!/usr/bin/env bash
set -euo pipefail

# confirm_best.sh
# Runs two confirmatory trainings with the current best parameters and logs results.
# Defaults are baked in but can be overridden by pre-setting env vars.
# Usage:
#   bash scripts/confirm_best.sh [--res 32|64]

# --- Common settings (overridable) ---
: "${RL_SAVE_PATH:=/depot/sbagchi/data/josh/RL/FindAndDefeatZerglings/results_split_advanced}"
: "${RL_LOG_DIR:=/depot/sbagchi/data/josh/RL/FindAndDefeatZerglings/logs}"
: "${SC2PATH:=/home/jmckerra/StarCraftII}"
: "${PYTORCH_CUDA_ALLOC_CONF:=expandable_segments:True}"
: "${RES:=32}"

export RL_SAVE_PATH RL_LOG_DIR SC2PATH PYTORCH_CUDA_ALLOC_CONF

# Flags
ALLOW_ENV=0
# Parse flags (supports --res <val> and --allow-env)
while [[ $# -gt 0 ]]; do
  case "$1" in
    --res)
      RES="$2"; shift 2 ;;
    --allow-env)
      ALLOW_ENV=1; shift ;;
    *)
      echo "[ERR] Unknown argument: $1" >&2; exit 1 ;;
  esac
done

# --- Training parameters (overridable) ---
export RL_NUM_EPISODES=${RL_NUM_EPISODES:-3000}
export RL_BATCH_SIZE=${RL_BATCH_SIZE:-8}
export RL_SCREEN_RES="$RES"
export RL_MINIMAP_RES="$RES"
export RL_REPLAY_MEMORY_SIZE=${RL_REPLAY_MEMORY_SIZE:-50000}
export RL_EPS_START=${RL_EPS_START:-0.90}
export RL_EPS_END=${RL_EPS_END:-0.05}

# Enforce best-known params by default; allow overrides only with --allow-env
if [[ "$ALLOW_ENV" -eq 1 ]]; then
  : "${RL_LEARNING_RATE:=0.00005}"
  : "${RL_EPS_DECAY:=20000}"
  : "${RL_TARGET_UPDATE_FREQ:=200}"
else
  RL_LEARNING_RATE="0.00005"
  RL_EPS_DECAY="20000"
  RL_TARGET_UPDATE_FREQ="200"
fi
export RL_LEARNING_RATE RL_EPS_DECAY RL_TARGET_UPDATE_FREQ

export RL_STEP_MUL=${RL_STEP_MUL:-8}

echo "[CFG] SAVE_PATH=$RL_SAVE_PATH LOG_DIR=$RL_LOG_DIR RES=$RES LR=$RL_LEARNING_RATE EPS_DECAY=$RL_EPS_DECAY TUF=$RL_TARGET_UPDATE_FREQ EPISODES=$RL_NUM_EPISODES allow_env=$ALLOW_ENV"

CSV="$RL_SAVE_PATH/confirm_results.csv"
if [[ ! -f "$CSV" ]]; then
  echo "timestamp_utc,run_id,seed,lr,eps_decay,target_update,win_rate,avg_reward,artifacts_path" > "$CSV"
fi

seeds=(4 6)
for seed in "${seeds[@]}"; do
  export RL_SEED="$seed"
  export RL_RUN_ID="$(date -u +%Y%m%d_%H%M%S)_confirm_best_seed${seed}"
  run_dir="$RL_SAVE_PATH/$RL_RUN_ID"
  mkdir -p "$run_dir"

  echo "[INFO] Starting confirm run: seed=$seed -> $RL_RUN_ID"
  python -u training_split.py 2>&1 | tee "$run_dir/train.log"

  # Append results from the JSON produced by training_split.py
  python - "$CSV" "$RL_RUN_ID" "$seed" "$RL_LEARNING_RATE" "$RL_EPS_DECAY" "$RL_TARGET_UPDATE_FREQ" "$run_dir" <<'PY'
import json, os, sys, datetime
csv_path, run_id, seed, lr, eps_decay, tuf, run_dir = sys.argv[1:]
res_path = os.path.join(run_dir, 'eval', 'test_results.json')
now = datetime.datetime.utcnow().isoformat() + 'Z'
win_rate = avg_reward = ''
try:
    with open(res_path) as f:
        data = json.load(f)
    win_rate = data.get('win_rate', '')
    avg_reward = data.get('avg_reward', '')
except Exception:
    pass
with open(csv_path, 'a') as f:
    f.write(f"{now},{run_id},{seed},{lr},{eps_decay},{tuf},{win_rate},{avg_reward},{run_dir}\n")
PY

echo "[INFO] Completed $RL_RUN_ID";

done
