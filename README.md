# Gossip-MultiFCL: Federated Continual Learning Without a Server

**MultiFCL** (NeurIPS 2025, *Federated Continual Learning via Orchestrating Multi-Scale Expertise*) trains a frozen
CLIP ViT-B/16 with small adapters and class heads across clients, through a central FedAvg server. This project
reproduces it and then removes the server: in **Gossip-MultiFCL (G3)** clients only talk to their peers, and it
reaches the server's accuracy.

> **Headline:** on CUB-200 (10 tasks, 10 clients, Dirichlet β = 0.05), G3 reaches **76.8 % Last** with no server,
> against **77.1 %** for the same model trained with one, over 3 seeds. Naive gossip collapses to **1.7 %**.

![Accuracy vs communication](results/plots/accuracy_vs_traffic.svg)

## The idea

Under heavy label skew (β = 0.05), a client holds no images for 78 % of the current task's classes. Naive gossip
(G1) averages whole models with equal weights, so clients that have never seen a class drag its head toward zero,
and accuracy collapses.

G3 uses **evidence-weighted push-sum** (Kempe et al., 2003) per class instead:

| Mechanism | What it does | Why it matters |
|---|---|---|
| Evidence weighting | Each client sends `(n_ic · row, n_ic)` for class `c`: real counts if it owns the class, `(0, 0)` otherwise | A client with no data for a class relays mass without diluting it |
| Old-row restore | Rows of classes from earlier tasks go back to their pre-training snapshot after local training | Undoes the drift that softmax causes on unrelated classes |
| Background consensus (`--gossip_g_bg`) | Old classes keep mixing every round with no new data injected | The only mechanism here that can give **positive backward transfer** |
| Consensus-then-freeze | Extra push-sum steps on adapters at the end of task 1, until clients agree within `--consensus_eps` | Adapters freeze in agreement rather than half-mixed |

Adapters and covariance (Σ) get the same push-sum, weighted by each client's sample count, matching the server
version's own weighting.

## Results

CUB-200, 10 tasks, 10 clients, Dirichlet β = 0.05. Mean ± std over seeds 42, 1 and 7. Traffic is all bytes on the
network divided by the 10 clients. From Table 4 of the report.

| System | Server? | Last (%) | Avg (%) | BWT | Traffic (MB/client) |
|---|---|---|---|---|---|
| MultiFCL, paper's reported numbers | yes | 77.2 | 84.9 | — | — |
| **B0** MultiFCL, our run | yes | 77.1 ± 0.3 | 84.1 ± 0.5 | −8.3 | 312 |
| **B1** local only | no | 1.5 ± 0.2 | 4.7 ± 0.0 | −13.2 | 0 |
| **G1** naive gossip | no | 1.7 ± 0.3 | 3.8 ± 0.6 | −15.9 | 367 |
| **G3**, g = 2 gossip steps per round | no | 75.2 ± 0.5 | 79.1 ± 0.7 | **+9.3** | **216** |
| **G3**, g = 5 gossip steps per round | no | **76.8 ± 0.4** | **83.9 ± 0.8** | −8.2 | 323 |

- **g = 5** comes within 0.3 Last and 0.2 Avg points of the server, for 3.5 % more traffic.
- **g = 2** cuts traffic by 31 % for 1.9 Last and 5.0 Avg points. Its BWT turns positive: background consensus
  keeps improving old classes after their task ends. The server baseline can't do this, because its BWT always
  equals −Forgetting.

### Label skew (β)

| β | G3 Last / Avg | G1 Last / Avg | Paper, reported | Seeds |
|---|---|---|---|---|
| 0.05 (extreme skew) | 76.8 / 83.9 | 1.7 / 3.8 | 77.2 / 84.9 | 3 |
| 0.1 | 76.7 / 84.0 | 1.8 / 3.8 | 77.7 / 84.9 | 1 |
| 0.5 (mild skew) | 76.0 / 82.9 | 3.1 / 6.7 | 78.5 / 84.5 | 1 |

G3 stays at 76 to 77 % Last from extreme to mild skew, and naive gossip never recovers.

### Ablations (g = 1, seed 42)

| Variant | Last (%) | Avg (%) | BWT | Traffic (MB/client) |
|---|---|---|---|---|
| G3 | 69.0 | 68.2 | +35.8 | 185 |
| without background consensus | 34.6 | 38.6 | −5.7 | 47 |
| without adapter consensus before freezing | 70.1 | 68.7 | +36.8 | 175 |

Background consensus is essential: without it Last accuracy halves. Adapter consensus before freezing brings no
measurable gain, so G3 could drop it.

## Quick start

```bash
cd code
pip install -r requirements.txt      # torch 1.13.1 + cu117, transformers 4.38.1
```

Put CUB-200-2011 in `code/resource/cub200/CUB_200_2011`. The `openai/clip-vit-base-patch16` weights download on
first use.

```bash
# Server baseline (B0)
python main.py --seed 42

# G3, the headline run: Last 77.17, Avg 84.32, BWT -8.30
python main.py --method GossipMultiFCL --gossip_mode evidence --gossip_steps 5 --feature_cache 1 --seed 42

# Baselines without a server
python main.py --method GossipMultiFCL --gossip_mode local_only --feature_cache 1 --seed 42   # B1
python main.py --method GossipMultiFCL --gossip_mode vanilla --gossip_fanout 2 --feature_cache 1 --seed 42   # G1
```

`--feature_cache 1` encodes images once after task 1, when the adapters freeze, which makes later tasks much
faster. SLURM scripts and sweep plans are in `code/scripts/`. Tests are in `code/tests/`, for example
`python tests/test_gossip.py` checks the push-sum maths.

## Repository layout

| Path | Contents |
|---|---|
| `report/Final_Project_Report.pdf` | The final project report |
| `slides/cs25mtech11011_MultiFCL.pdf` | Phase 1 slides: the base paper, MultiFCL |
| `slides/Gossip_MultiFCL_NoveltyA.pdf` | Phase 2 slides: Gossip-MultiFCL (Novelty A) |
| `code/methods_clip/MultiFCL.py` | Baseline with the server |
| `code/methods_clip/GossipMultiFCL.py` | B1, G1 and G3 without a server |
| `code/utils/gossip.py` | Topology, push-sum and byte accounting |
| `code/utils/metrics.py` | Last, Avg, BWT, Forgetting, cross-client transfer |
| `code/README.md` | Detailed notes for each milestone (M0 to M4b) |
| `results/m0` … `results/m4b` | Metrics JSON (`runs/`) and logs (`logs/`) by milestone. Later milestones repeat earlier runs as identical copies. Checkpoints are left out. |
| `results/LOG_INDEX.md` | Maps the early runs to their logs |

## Where the slides' numbers come from

Each result file holds the run's configuration (`run`), its final metrics (`system`: `last`, `avg`, `bwt`,
`forgetting`) and a per-round trace including bytes sent.

| Slide row | Files in `results/` | Last / Avg |
|---|---|---|
| B0, our run (server) | `m0/runs/B0_cub200_beta0.05_T10_K10_ad8_seed*.json` | 77.15 / 84.09 |
| B1 local only | `m4/runs/B1_*_seed*.json` | 1.53 / 4.72 |
| G1 naive gossip | `m4/runs/G1_*beta0.05*_seed*.json` | 1.71 / 3.84 |
| G3, g = 2 | `m4/runs/G3_*beta0.05*gsteps2_*.json` | 75.24 / 79.11 |
| G3, g = 5 | `m4/runs/G3_*beta0.05*gsteps5_gbg1_eps0.001_fc_seed*.json` | 76.82 / 83.90 |
| G3, g = 1 (seed 42), without adapter consensus | `m4/runs/G3_*gsteps1_gbg1_eps0.001_fc_seed42.json` | 70.07 / 68.68 (full G3 at g = 1, in the `_cms50_` file, is 69.01 / 68.15) |
| G3, g = 10 (seed 42) | `m4/runs/G3_*gsteps10_*.json` | 77.16 / 84.23 |
| Skew sweep, β 0.1 and 0.5 (seed 42) | `m4b/runs/G1_*beta0.1*`, `G1_*beta0.5*`, `G3_*beta0.1*`, `G3_*beta0.5*` | Last: G3 76.72 and 76.03, G1 1.78 and 3.08 |

## Author

Harshavardhan Raj M (CS25MTECH11011), IIT Hyderabad. Final project for CS6113 Representation Learning.
