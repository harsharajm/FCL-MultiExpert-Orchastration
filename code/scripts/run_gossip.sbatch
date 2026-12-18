#!/bin/bash
#SBATCH --job-name=gossip
#SBATCH --partition=cse-gpu-all
#SBATCH --gres=gpu:1
#SBATCH --output=results/logs/%x_%j.out
#SBATCH --error=results/logs/%x_%j.err

# GossipMultiFCL: B1 (local_only) or G1 (vanilla gossip). --feature_cache 1 is close to
# required here - unlike B0, every task (not just the first) evaluates num_clients
# separate models per round, so the per-client cache (methods_clip/GossipMultiFCL.py)
# pays for itself fast. Submit from the code directory:
#
#   mkdir -p results/logs
#   sbatch --job-name=b1 scripts/run_gossip.sbatch --method GossipMultiFCL \
#       --gossip_mode local_only --feature_cache 1 --seed 42
#   sbatch --job-name=g1 scripts/run_gossip.sbatch --method GossipMultiFCL \
#       --gossip_mode vanilla --topology complete --gossip_fanout 2 --gossip_steps 1 \
#       --feature_cache 1 --seed 42

cd "$SLURM_SUBMIT_DIR"
~/.conda/envs/learn/bin/python main.py "$@"
