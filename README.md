# Federated Continual Learning: MultiFCL and Gossip-MultiFCL (Novelty A)

| Item | What it is |
|---|---|
| `report/Final_Project_Report.pdf` | The final project report |
| `slides/cs25mtech11011_MultiFCL.pdf` | PPT 1 (Phase 1): the base paper, MultiFCL (NeurIPS 2025) |
| `slides/Gossip_MultiFCL_NoveltyA.pdf` | PPT 2 (Phase 2): Novelty A, MultiFCL without a server, clients gossip (G3) |
| `code/` | The complete code: the baseline (`methods_clip/MultiFCL.py`) and the novelty (`methods_clip/GossipMultiFCL.py`); its own README is `code/README.md` |
| `results/` | Metrics JSON (`m*/runs/`) and logs (`m*/logs/`) of every run, by milestone m0 to m4b. Later milestones repeat earlier runs as identical copies. `LOG_INDEX.md` maps the early runs to their logs. Model checkpoints are left out. |

## Where the slides' numbers come from

Each result file holds the run's full configuration (`run`), its final metrics (`system`: `last`, `avg`, `bwt`,
`forgetting`) and a per-round trace including the bytes sent. All runs use CUB-200, 10 tasks and 10 clients with a
Dirichlet beta = 0.05 split unless noted. Rows with three files are averaged over seeds 42, 1 and 7, as on the slides.

| Slide row | Files in `results/` | Last / Avg |
|---|---|---|
| B0, our run (server) | `m0/runs/B0_cub200_beta0.05_T10_K10_ad8_seed*.json` | 77.15 / 84.09 |
| B1 local-only | `m4/runs/B1_*_seed*.json` | 1.53 / 4.72 |
| G1 naive gossip | `m4/runs/G1_*beta0.05*_seed*.json` | 1.71 / 3.84 |
| G3, g = 2 | `m4/runs/G3_*beta0.05*gsteps2_*.json` | 75.24 / 79.11 |
| G3, g = 5 | `m4/runs/G3_*beta0.05*gsteps5_gbg1_eps0.001_fc_seed*.json` | 76.82 / 83.90 |
| G3, g = 1 (seed 42) | `m4/runs/G3_*gsteps1_gbg1_eps0.001_fc_seed42.json` | 70.07 / 68.68 |
| G3, g = 10 (seed 42) | `m4/runs/G3_*gsteps10_*.json` | 77.16 / 84.23 |
| Skew sweep, beta 0.1 and 0.5 (seed 42) | `m4b/runs/G1_*beta0.1*`, `G1_*beta0.5*`, `G3_*beta0.1*`, `G3_*beta0.5*` | Last: G3 76.72 and 76.03, G1 1.78 and 3.08 |

## Headline run

G3, g = 5, seed 42, from `code/`:

```bash
python main.py --method GossipMultiFCL --gossip_mode evidence --gossip_steps 5 --feature_cache 1 --seed 42
```

It reports Last 77.17, Avg 84.32, BWT -8.30, the stored result
`results/m4/runs/G3_cub200_beta0.05_T10_K10_ad8_complete_fanout2_gsteps5_gbg1_eps0.001_fc_seed42.json`.
The run needs CUB-200-2011 in `code/resource/cub200/CUB_200_2011` and downloads the
`openai/clip-vit-base-patch16` weights on first use.
