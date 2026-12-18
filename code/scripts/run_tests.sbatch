#!/bin/bash
#SBATCH --job-name=m5_tests
#SBATCH --partition=cse-gpu-all
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
#SBATCH --exclude=dgx-v100-01
#SBATCH --output=results/logs/%x_%j.out
#SBATCH --error=results/logs/%x_%j.err

# Model-free unit tests, then a tiny end-to-end G3 run (fake CLIP, CPU) for each of the four
# M5 ablation switches, so a typo cannot waste a one-hour cluster job. Submit from the code
# directory:  sbatch scripts/run_tests.sbatch

cd "$SLURM_SUBMIT_DIR"
set -e
PY=~/.conda/envs/learn/bin/python
OUT=${TMPDIR:-/tmp}/m5_smoke_$$
mkdir -p "$OUT"

$PY tests/test_run_tag.py
$PY tests/test_gossip.py
$PY tests/check_g3.py

for flags in "--evidence_weighting equal" "--restore_old_rows 0" "--gossip_g_bg 0" "--consensus_max_steps 0"; do
  echo "=== smoke: $flags"
  $PY tests/smoke_run.py --code_root . --out_dir "$OUT" --method GossipMultiFCL --gossip_mode evidence \
      --gossip_fanout 2 --gossip_steps 2 --feature_cache 1 $flags
done
echo "ALL TESTS PASSED"
