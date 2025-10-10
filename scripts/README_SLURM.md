# SLURM Job Submission for ARL RL E1 Training

This directory contains scripts for submitting Stage E1 training jobs to the Gilbreth SLURM cluster.

## Files

- `run_e1.sh` - Main SLURM job script with embedded SBATCH directives
- `submit_e1_job.sh` - Convenience wrapper for job submission with parameter validation
- `README_SLURM.md` - This documentation

## Quick Start

### Option 1: Direct Submission (Simple)

```bash
# Submit with default parameters (12 hours, 32x32 resolution, seeds 4,6,8)
sbatch scripts/run_e1.sh

# Submit with custom resolution
sbatch scripts/run_e1.sh --res 64

# Submit with custom parameters
sbatch scripts/run_e1.sh --res 32 --seeds "4 6 8 10" --episodes 5000
```

### Option 2: Using the Wrapper (Recommended)

```bash
# Find your account (group name)
slist

# Submit with required account and defaults (A30/standby)
bash scripts/submit_e1_job.sh --account <your_account>

# Submit with custom SLURM settings
bash scripts/submit_e1_job.sh --account <your_account> --time 08:00:00 --partition a30 --qos standby --gpus 1

# Submit with custom training parameters
bash scripts/submit_e1_job.sh --account <your_account> --res 64 --seeds "4 6" --episodes 5000

# Dry run to see what would be submitted
bash scripts/submit_e1_job.sh --account <your_account> --dry-run --time 06:00:00 --res 64

# Get help
bash scripts/submit_e1_job.sh --help
```

## SLURM Configuration

Gilbreth requires that you specify an account, a partition, and (optionally) a QOS at submit time. Your account is your group’s account (not "standby"). Find it with:

```
slist
```

The job script includes the following SBATCH defaults (you can override them at submit time):

```bash
#SBATCH --job-name=E1_Training
#SBATCH --output=e1_training_%j.out     # %j = job ID
#SBATCH --error=e1_training_%j.err
#SBATCH --ntasks=1                    # One task
#SBATCH --gres=gpu:1                  # Request one GPU
#SBATCH --cpus-per-task=4             # CPU cores per task
#SBATCH --mem=50G                     # Memory per job
#SBATCH --partition=a30               # Default GPU partition (override if needed)
#SBATCH --qos=standby                 # Default QOS (override if needed)
#SBATCH --time=12:00:00               # 12 hour time limit
# NOTE: Do NOT hardcode your account in the script. Pass it at submit time.
```

## Environment Setup

The script automatically:
- Loads the `anaconda` module
- Activates conda environment: `/depot/sbagchi/data/preeti/anaconda3/envs/gpu`
- Validates PyTorch and CUDA availability
- Performs pre-flight checks on directories and files

## Training Parameters

Default E1 training configuration:
- **Episodes**: 10,000 per seed
- **Seeds**: 4, 6, 8
- **Resolution**: 32x32
- **Batch size**: 4 (memory optimized)
- **Replay buffer**: 100,000
- **Learning rate**: 5e-5
- **Target update frequency**: 300
- **Algorithm**: Double DQN with Cosine LR scheduling

## Output Files

After job completion, you'll find:
- `e1_training_{JOB_ID}.out` - Standard output
- `e1_training_{JOB_ID}.err` - Standard error  
- Individual run results in `$RL_SAVE_PATH/{RUN_ID}/`
- Aggregated results in `$RL_SAVE_PATH/e1_results.csv`

## Monitoring Jobs

```bash
# Check job status
squeue -u $USER

# Check specific job
squeue -j JOB_ID

# View job details
scontrol show job JOB_ID

# Cancel job if needed
scancel JOB_ID
```

## Common Issues & Solutions

### Job Fails to Start
- Check SLURM account/queue: `sacctmgr show associations user=$USER`
- Verify time limit is reasonable for your account
- Check node availability: `sinfo`

### Out of Memory Errors
- Reduce batch size using `--allow-env` flag in original script
- Use lower resolution (32x32 instead of 64x64)
- Check GPU memory usage: `nvidia-smi` on compute node

### Missing Dependencies
- Ensure conda environment `/depot/sbagchi/data/preeti/anaconda3/envs/gpu` is available
- Check if StarCraft II is installed at `$SC2PATH`
- Verify training script `training_split.py` exists

## Example Job Submissions

```bash
# Short test run (2 hours, fewer episodes)
bash scripts/submit_e1_job.sh --time 02:00:00 --episodes 1000 --seeds "4"

# Production run with priority queue
bash scripts/submit_e1_job.sh --time 18:00:00 --account priority --res 32

# High-resolution run
bash scripts/submit_e1_job.sh --time 20:00:00 --res 64 --episodes 15000
```

## Getting Help

```bash
# Wrapper help
bash scripts/submit_e1_job.sh --help

# SLURM documentation
man sbatch
man squeue
man scontrol
```