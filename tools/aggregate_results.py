#!/usr/bin/env python3
import os, json, csv
from glob import glob

# Aggregates all eval/test_results.json under RL_SAVE_PATH into a CSV.
# Usage: RL_SAVE_PATH=/home/jmckerra/ARL-RL/runs python tools/aggregate_results.py

SAVE_ROOT = os.environ.get('RL_SAVE_PATH', '/home/jmckerra/ARL-RL/runs')
OUT_CSV = os.path.join(SAVE_ROOT, 'sweep_summary.csv')

rows = []
for run_dir in sorted(glob(os.path.join(SAVE_ROOT, '*'))):
    eval_path = os.path.join(run_dir, 'eval', 'test_results.json')
    cfg_path = os.path.join(run_dir, 'config.json')
    if not os.path.isfile(eval_path):
        continue
    run_id = os.path.basename(run_dir)
    try:
        with open(eval_path) as f:
            res = json.load(f)
    except Exception:
        res = {}
    # Try to recover key params from config.json (if present)
    params = {}
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path) as f:
                cfg = json.load(f)
            params = cfg.get('config', {})
            env = cfg.get('env', {})
        except Exception:
            env = {}
    else:
        env = {}
    rows.append({
        'run_id': run_id,
        'win_rate': res.get('win_rate', ''),
        'avg_reward': res.get('avg_reward', ''),
        'episodes_tested': res.get('test_episodes', ''),
        'map': res.get('map', ''),
        'lr': env.get('RL_LEARNING_RATE', ''),
        'eps_decay': env.get('RL_EPS_DECAY', ''),
        'target_update': env.get('RL_TARGET_UPDATE_FREQ', ''),
        'batch_size': env.get('RL_BATCH_SIZE', ''),
        'screen_res': env.get('RL_SCREEN_RES', ''),
        'minimap_res': env.get('RL_MINIMAP_RES', ''),
        'artifacts_path': run_dir,
    })

header = ['run_id','win_rate','avg_reward','episodes_tested','map','lr','eps_decay','target_update','batch_size','screen_res','minimap_res','artifacts_path']
with open(OUT_CSV, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=header)
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote {len(rows)} rows to {OUT_CSV}")
