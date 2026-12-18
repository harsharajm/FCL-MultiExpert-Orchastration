#!/bin/bash
#SBATCH --job-name=b0
#SBATCH --partition=cse-gpu-all
#SBATCH --gres=gpu:1
#SBATCH --output=results/logs/%x_%j.out
#SBATCH --error=results/logs/%x_%j.err

# Centralized MultiFCL baseline (B0) with the evaluation harness.
# Defaults (utils/options.py) = your earlier runs: CUB-200, 10 tasks, 10 clients,
# Dirichlet beta 0.05, adapter_dim 8. Extra arguments are passed through to main.py.
#
# Submit from the code directory (results/logs must exist first - SLURM won't create it):
#   mkdir -p results/logs
#   for s in 42 7 1; do sbatch --job-name=b0_s$s scripts/run_b0.sbatch --seed $s; done

cd "$SLURM_SUBMIT_DIR"
~/.conda/envs/learn/bin/python main.py "$@"
