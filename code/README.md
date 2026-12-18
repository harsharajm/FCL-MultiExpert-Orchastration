## Federated Continual Learning via Orchestrating Multi-Scale Expertise

## Setup

To run the code, you need the following dependencies:

- torch==1.12.1

- numpy==1.21.0

- sklearn==1.2.2

You can simply run 

```python
pip install -r requirements.txt
```

## Download dataset

Create `"path/to/data"` directory under the root of this project.

Download datasets, and put them into `"path/to/data"`.

## Run the script

Quick launch the experiment by running the script:

```
python main.py
```
## Evaluation harness (M0 of `../NOVELTY_PLAN.md`)

Copied from `~/pytorch` (the patched, runnable version). The only change to training code
is read-only bookkeeping; `tests/check_readonly.py` proves the training run is identical.

Each run now also prints `TASKACC` (per-task accuracy after every task) and `SUMMARY`, and
writes `results/runs/<tag>.json` with the full metric tower from `utils/metrics.py`:
Last / Avg / F_paper (paper), Forgetting / BWT, spread across clients, cross-client transfer
matrix, never-seen-class accuracy, and bytes sent.

```bash
python tests/test_metrics.py        # metric math, hand-checked cases
python tests/check_readonly.py      # tiny CPU run vs ~/pytorch: training must be identical
```

Cluster (one job per seed, from this directory):

```bash
mkdir -p results/logs
for s in 42 7 1; do sbatch --job-name=b0_s$s scripts/run_b0.sbatch --seed $s; done
python scripts/summarize_runs.py results/runs/B0_*.json
```

## Feature cache and task-1 checkpoint (M1)

After task 1 the adapters freeze, so the encoder is a fixed function. `--feature_cache 1`
encodes every later-task training image and every test image once, then trains the heads
and evaluates on those features. Task 1 is unchanged.

- Exact apart from one thing: the original code keeps adapter dropout active while training
  heads, and cached features have none. With `--adapter_dropout 0` a cached run matches an
  uncached one (`tests/check_cache.py`); with the default 0.1 it is validated against M0 on
  the cluster.
- `--save_task0 <path>` writes a checkpoint right after task 1 (parameters, metrics so far,
  feature cache, random state). `--resume_task0 <path>` starts from it and continues exactly
  as the original run would have. A checkpoint made with a different config is refused.

```bash
python tests/check_cache.py
sbatch scripts/run_b0.sbatch --seed 42 --feature_cache 1 --save_task0 results/ckpt/seed42_task0.pt
sbatch scripts/run_b0.sbatch --seed 42 --feature_cache 1 --resume_task0 results/ckpt/seed42_task0.pt
```

## Run naming (fixed after M1)

Every run now writes `results/logs/<run_tag>.log` itself - the exact function that names
the metrics JSON also names the log, so `ls results/logs/ results/runs/` shows the pairing
directly. `<run_tag>.log` starts with the resolved config as plain `CONFIG key=value` lines,
and captures a crash (traceback + `FAILED`) if the run dies mid-way, so the file is
self-describing even copied out of context. `--log_dir` controls where it goes (default
`results/logs`, alongside SLURM's own `%x_%j.out`/`.err`, which are kept as a secondary
crash log for failures that happen before this file opens).

This replaced hand-typing a short `sbatch --job-name` per sweep (`b0_s42`, `fc_s42`, ...),
which was fine for one axis (seed) but does not scale once gossip variants add aggregator /
topology / fanout / gossip-steps / participation on top. M0's and M1's logs predate this and
were matched to their JSON after the fact - `scripts/build_log_index.py`, checked against
its own regression tests in `tests/test_log_index.py` - written once to `results/LOG_INDEX.md`
and not needed again.

## Decentralized baselines: B1, G1 (M2)

`GossipMultiFCL` (`--method GossipMultiFCL`) subclasses `MultiFCL` - no server, every
client keeps and is evaluated on its own params. Reuses `train_client` and the input
helpers unchanged; only aggregation and evaluation are overridden.

- `--gossip_mode local_only` (**B1**): zero communication, the lower bound.
- `--gossip_mode vanilla` (**G1**): after every round, active clients read a snapshot of
  `--gossip_fanout` peers (`--topology complete|ring`) and average ALL trainable
  parameters unweighted (`utils/gossip.py`) - deliberately naive, the "before" baseline
  a real gossip method (G3, not yet built) has to beat.

Feature caching goes per-client here (`--feature_cache 1`): unlike B0, gossip clients can
end task 1 with different adapters, so one shared cache would be wrong.

```bash
python tests/test_gossip.py             # topology / mixing / snapshot-semantics / bytes math
python tests/check_gossip_baselines.py  # B1 moves 0 bytes; G1 converges/scales correctly
sbatch scripts/run_gossip.sbatch --method GossipMultiFCL --gossip_mode local_only --feature_cache 1 --seed 42
sbatch scripts/run_gossip.sbatch --method GossipMultiFCL --gossip_mode vanilla --gossip_fanout 2 --feature_cache 1 --seed 42
```

**1-seed CUB (β=0.05) result: both collapse to ~2% Last vs B0's 77%** - each client only
ever trains on 35-55/200 classes but is evaluated, like B0, against all classes seen
system-wide. Confirmed real, not a bug. Full analysis: `../NOVELTY_PLAN.md` §3.2.

## G3: evidence-weighted push-sum (M3, the proposed method)

`--gossip_mode evidence` on `GossipMultiFCL`. Where G1 averages full parameter snapshots,
G3 runs real push-sum (Kempe et al.) per class: each client contributes `(n_ic * row, n_ic)`
- real evidence if it owns class c this task, `(0, 0)` otherwise - so a client with no data
for a class relays mass through the network without ever diluting it (proven in
`tests/test_gossip.py`). Sigma and (task-1 only) adapters get the same treatment, weighted
by each client's task sample count, matching the centralized code's own weighting.

Three extra mechanisms beyond plain push-sum:
- **Old-row restore**: after training, a class from a previous task has its row put back to
  its pre-training snapshot, undoing the small drift cross-entropy's softmax term causes
  even on unrelated classes.
- **Background consensus** (`--gossip_g_bg`): old classes' push-sum state keeps mixing every
  round with no fresh injection - the only mechanism in this project that can produce
  positive backward transfer (B0 structurally cannot: BWT = -Forgetting always, per M0).
- **Consensus-then-freeze**: at the end of task 1, extra push-sum-only steps run on the
  adapters until cross-client disagreement drops below `--consensus_eps` (or
  `--consensus_max_steps` is hit), before they freeze for good.

```bash
python tests/test_gossip.py   # push-sum math: mass conservation, weighted-average
                               # convergence, zero-evidence relay without dilution
python tests/check_g3.py      # end-to-end: old-row freeze/background-mix, consensus-then-
                               # freeze fires, G3 beats G1 under heterogeneity, fewer bytes
sbatch scripts/run_gossip.sbatch --method GossipMultiFCL --gossip_mode evidence \
    --gossip_fanout 2 --gossip_steps 5 --gossip_g_bg 1 --feature_cache 1 --seed 42
```

**1-seed CUB (β=0.05) result: G3 matches B0 on every headline metric (Last 77.17 vs
B0's 77.15±0.34) with no server** - vs B1/G1's ~2% collapse. Consensus-then-freeze needed
zero extra steps (regular mixing already converged adapters to 3.6e-5 disagreement);
background consensus visibly keeps old classes mixed (`old_row_disagreement_mean` stayed
under 0.003 throughout) but did not flip BWT positive at this g - explained, and the
actual test proposed, in `../NOVELTY_PLAN.md` §3.3.

## M4: 3 seeds, the g-sweep, H3/H4 ablations

`scripts/sweep.py` submits a batch of runs from a JSON plan (`scripts/plans/*.json`),
naming each job's SLURM name and self-named log/JSON consistently, and supports
`--exclude <node>` for a cluster node that turned out to be routinely oversubscribed by
other users (see its own `--help` / the comment in the script for how that was found).

Results (`results/m4/`): B0/B1/G1/G3(g=5) all now at 3 seeds - H1 and H2 hold with real
seed-to-seed variance, not one lucky seed. A g-sweep (1, 2, 5, 10) shows accuracy climbing
steeply then flattening by g=5. **H4 (background consensus gives positive BWT) is
confirmed cleanly**: BWT flips from B0's structural −8.25 to **+36.77 at g=1** and +9.30
at g=2, traced round-by-round to real, monotonic push-sum convergence (not an artifact).
**H3 (consensus-then-freeze) is not confirmed**: at g=1, an 860x reduction in adapter
disagreement (0.318→0.00037, from 8 extra freeze-only steps) produced no measurable
accuracy difference. Full numbers and reasoning: `../NOVELTY_PLAN.md` §3.4.

One real bug from this pass: two ablation configs differing only in
`--consensus_max_steps` collided on the same `run_tag()` (that flag wasn't in it) and one
silently overwrote the other's completed 1h18m job. Fixed (the tag now includes every
evidence-mode flag) and covered by `tests/test_run_tag.py`.

```bash
python tests/test_run_tag.py            # would have caught the naming collision
python scripts/sweep.py plan.json                          # dry run
python scripts/sweep.py plan.json --exclude dgx-v100-01 --submit
```

## M4b part 1: β-heterogeneity sweep

`scripts/plans/m4b_beta_sweep.json` reruns G1 and G3 (g=5) at β=0.1 and β=0.5
(all other settings match M4's β=0.05 default) to check whether G3's advantage
is specific to one skew setting.

Results (`results/m4b/`): **G3 stays flat across a 10x change in β**
(76.82 → 76.72 → 76.03 Last, for β = 0.05/0.1/0.5 — well inside the ±0.38
seed noise already measured at β=0.05). G1 stays broken throughout
(1.71 → 1.78 → 3.08) — it does not meaningfully recover even as client data
gets more uniform. Full numbers: `../NOVELTY_PLAN.md` §3.5.
