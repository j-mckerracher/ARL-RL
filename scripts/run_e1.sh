#!/usr/bin/env bash
set -euo pipefail

# run_e1.sh — Stage E1 automation (Double DQN + LR scheduler) for seeds 4,6,8
# Runs long trainings sequentially and appends results to e1_results.csv
# Usage:
#   bash scripts/run_e1.sh [--res 32|64] [--seeds "4 6 8"] [--episodes 10000]

# --- Defaults (overridable via flags) ---
: "${RL_SAVE_PATH:=/depot/sbagchi/data/josh/RL/FindAndDefeatZerglings/results_split_advanced}"
: "${RL_LOG_DIR:=/depot/sbagchi/data/josh/RL/FindAndDefeatZerglings/logs}"
: "${SC2PATH:=/home/jmckerra/StarCraftII}"
: "${PYTORCH_CUDA_ALLOC_CONF:=expandable_segments:True,garbage_collection_threshold:0.7,max_split_size_mb:128}"

RES=32
SEEDS=(4 6 8)
EPISODES=10000

ALLOW_ENV=0
# --- Parse flags ---
while [[ $# -gt 0 ]]; do
  case "$1" in
    --res)
      RES="$2"; shift 2 ;;
    --seeds)
      IFS=' ' read -r -a SEEDS <<< "$2"; shift 2 ;;
    --episodes)
      EPISODES="$2"; shift 2 ;;
    --allow-env)
      ALLOW_ENV=1; shift ;;
    *)
      echo "[ERR] Unknown argument: $1" >&2; exit 1 ;;
  esac
done

export RL_SAVE_PATH RL_LOG_DIR SC2PATH PYTORCH_CUDA_ALLOC_CONF

# --- E1 training parameters (with optional env override) ---
if [[ "$ALLOW_ENV" -eq 1 ]]; then
  : "${RL_NUM_EPISODES:=$EPISODES}"
  : "${RL_BATCH_SIZE:=4}"  # Reduced from 8 for memory safety on contended GPUs
  : "${RL_SCREEN_RES:=$RES}"
  : "${RL_MINIMAP_RES:=$RES}"
  : "${RL_REPLAY_MEMORY_SIZE:=100000}"
  : "${RL_EPS_START:=0.90}"
  : "${RL_EPS_END:=0.01}"
  : "${RL_EPS_DECAY:=100000}"
  : "${RL_LEARNING_RATE:=0.00005}"
  : "${RL_TARGET_UPDATE_FREQ:=300}"
  : "${RL_STEP_MUL:=16}"
else
  export RL_NUM_EPISODES="$EPISODES"
  export RL_BATCH_SIZE=4  # Reduced from 8 for memory safety on contended GPUs
  export RL_SCREEN_RES="$RES"
  export RL_MINIMAP_RES="$RES"
  export RL_REPLAY_MEMORY_SIZE=100000
  export RL_EPS_START=0.90
  export RL_EPS_END=0.01
  export RL_EPS_DECAY=100000
  export RL_LEARNING_RATE=0.00005
  export RL_TARGET_UPDATE_FREQ=300
  export RL_STEP_MUL=16
fi

# Stage E1 flags are defaults in code (USE_DOUBLE_DQN=True, LR_SCHEDULER=cosine)
# We log the effective configuration below as a sanity check.
echo "[CFG] E1 run: RES=$RES EPISODES=$EPISODES BATCH=${RL_BATCH_SIZE} REPLAY=100k LR=5e-5 EPS=(0.9→0.01 @100k) TUF=300 STEP_MUL=16"

echo "[INFO] Seeds: ${SEEDS[*]}"

CSV="$RL_SAVE_PATH/e1_results.csv"
if [[ ! -f "$CSV" ]]; then
  echo "timestamp_utc,run_id,seed,lr,eps_decay,target_update,win_rate,avg_reward,artifacts_path" > "$CSV"
fi

for seed in "${SEEDS[@]}"; do
  export RL_SEED="$seed"
  export RL_RUN_ID="$(date -u +%Y%m%d_%H%M%S)_E1_seed${seed}"
  run_dir="$RL_SAVE_PATH/$RL_RUN_ID"
  mkdir -p "$run_dir"

  echo "[INFO] Starting E1 seed=$seed -> $RL_RUN_ID (RES=$RES)"
  python -u training_split.py 2>&1 | tee "$run_dir/train.log"

  # Append results
  python - "$CSV" "$RL_RUN_ID" "$seed" "$run_dir" <<'PY'
import json, os, sys, datetime
csv_path, run_id, seed, run_dir = sys.argv[1:]
res_path = os.path.join(run_dir, 'eval', 'test_results.json')
cfg_path = os.path.join(run_dir, 'config.json')
now = datetime.datetime.utcnow().isoformat() + 'Z'
win_rate = avg_reward = lr = eps_decay = tuf = ''
try:
    with open(res_path) as f:
        data = json.load(f)
    win_rate = data.get('win_rate', '')
    avg_reward = data.get('avg_reward', '')
except Exception:
    pass
try:
    with open(cfg_path) as f:
        cfg = json.load(f)
    env = cfg.get('env', {})
    lr = env.get('RL_LEARNING_RATE', '')
    eps_decay = env.get('RL_EPS_DECAY', '')
    tuf = env.get('RL_TARGET_UPDATE_FREQ', '')
except Exception:
    pass
with open(csv_path, 'a') as f:
    f.write(f"{now},{run_id},{seed},{lr},{eps_decay},{tuf},{win_rate},{avg_reward},{run_dir}\n")
print(f"[OK] Appended results for {run_id}")
PY

echo "[INFO] Completed $RL_RUN_ID";

done

echo "[DONE] Wrote results to $CSV"
