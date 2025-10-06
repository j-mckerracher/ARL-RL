#!/usr/bin/env bash
set -euo pipefail

# wait_and_run_e1.sh — Wait for GPU memory headroom, then launch Stage E1
# Usage examples:
#   # default: wait for any GPU to have >= 2048 MB free, then run seeds 4/6/8 at 32x32
#   bash scripts/wait_and_run_e1.sh -- --res 32
#
#   # specify GPU index and thresholds, pass flags to run_e1.sh after --
#   bash scripts/wait_and_run_e1.sh --gpu 0 --min-free 3072 --sleep 120 -- --res 32 --seeds "4 6 8" --episodes 10000
#
# Notes:
# - Flags before "--" configure waiting behavior and GPU selection.
# - Flags after  "--" are forwarded to scripts/run_e1.sh.

GPU_INDEX=""
MIN_FREE_MB=2048
SLEEP_SEC=300

# Parse wait-and-run flags until "--"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)
      GPU_INDEX="$2"; shift 2 ;;
    --min-free)
      MIN_FREE_MB="$2"; shift 2 ;;
    --sleep)
      SLEEP_SEC="$2"; shift 2 ;;
    --)
      shift; break ;;
    *)
      echo "[ERR] Unknown flag: $1" >&2; exit 1 ;;
  esac
done

# Remaining args are passed to run_e1.sh
PASS_ARGS=("$@")

query_any() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | sort -nr | head -1
}

query_gpu() {
  # query index,memory.free and pick the row matching GPU_INDEX
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null \
    | awk -F ", " -v gid="$GPU_INDEX" '$1==gid {print $2; exit}'
}

while true; do
  if [[ -n "$GPU_INDEX" ]]; then
    free_mb=$(query_gpu || echo "0")
  else
    free_mb=$(query_any || echo "0")
  fi
  free_mb=${free_mb:-0}
  if [[ "$free_mb" =~ ^[0-9]+$ ]] && [[ "$free_mb" -ge "$MIN_FREE_MB" ]]; then
    echo "$(date -u) ready: free=${free_mb}MB (threshold=${MIN_FREE_MB}MB)"
    break
  fi
  echo "$(date -u) waiting: free=${free_mb}MB (threshold=${MIN_FREE_MB}MB)"
  sleep "$SLEEP_SEC"
done

if [[ -n "$GPU_INDEX" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
  echo "[INFO] Exported CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
fi

# Launch Stage E1 script with pass-through arguments
bash "$(dirname "$0")/run_e1.sh" "${PASS_ARGS[@]}"
