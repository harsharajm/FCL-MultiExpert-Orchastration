"""
Submit a batch of gossip/baseline runs as SLURM jobs, one sbatch call per config, with a
job name derived the same way run_tag() names the JSON/log - so `squeue` output and the
eventual results/runs/*.json line up without cross-referencing anything by hand. This
replaces hand-composing individual `sbatch ... --seed 42 --foo bar` calls, the way M0-M3
did it, which does not scale past a handful of jobs without risking a copy-paste mistake.

Run ON THE CLUSTER, from the code directory (this script only calls sbatch/squeue, it
does not train anything itself):

    python scripts/sweep.py plan.json            # print the jobs it would submit
    python scripts/sweep.py plan.json --submit    # actually submit them

plan.json is a list of objects, each a full CLI arg list for main.py, e.g.:

    [
      {"args": ["--method", "GossipMultiFCL", "--gossip_mode", "evidence",
                "--gossip_steps", "1", "--seed", "42"]},
      {"args": ["--method", "MultiFCL", "--seed", "7"]}
    ]

Each config also accepts an optional "sbatch" script path (default scripts/run_gossip.sbatch
for --method GossipMultiFCL, scripts/run_b0.sbatch otherwise) and "job_name" to override the
derived name. --feature_cache 1 is NOT added automatically - include it in "args" explicitly
when you want it (every real-scale run in this project so far has).
"""

import argparse
import json
import subprocess
import sys


MODE_PREFIX = {"local_only": "B1", "vanilla": "G1", "evidence": "G3"}


def job_name(cfg):
    if "job_name" in cfg:
        return cfg["job_name"]
    args = cfg["args"]
    kv = dict(zip(args[::2], args[1::2]))  # good enough for --flag value pairs; flags with
                                            # no value (there are none in this project) would
                                            # misalign, so plan.json must stick to that form
    method = kv.get("--method", "MultiFCL")
    mode = kv.get("--gossip_mode", "local_only")  # matches utils/options.py's own default
    prefix = MODE_PREFIX[mode] if method == "GossipMultiFCL" else "B0"
    bits = [prefix]
    for flag, tag in [("--gossip_steps", "g"), ("--gossip_fanout", "fo"),
                      ("--gossip_g_bg", "gbg"), ("--consensus_max_steps", "cms"),
                      ("--split_beta", "b")]:
        if flag in kv:
            bits.append(f"{tag}{kv[flag]}")
    bits.append(f"s{kv.get('--seed', '42')}")
    return "_".join(bits)


def default_sbatch(cfg):
    kv = dict(zip(cfg["args"][::2], cfg["args"][1::2]))
    return cfg.get("sbatch", "scripts/run_gossip.sbatch" if kv.get("--method") == "GossipMultiFCL"
                    else "scripts/run_b0.sbatch")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("plan", help="JSON file: a list of {\"args\": [...], \"sbatch\"?: ..., \"job_name\"?: ...}")
    p.add_argument("--submit", action="store_true", help="actually call sbatch (default: dry run)")
    p.add_argument("--exclude", default="",
                   help="SLURM node(s) to exclude for every job in this batch, e.g. a node "
                        "already oversubscribed by other users' jobs - a shared GPU node "
                        "running several other processes can OOM a CLIP/ViT job even when "
                        "SLURM itself reports it as schedulable (learned the hard way: "
                        "dgx-v100-01 OOM'd 4/4 jobs placed on it while already running "
                        "~10 other users' processes, sacct: 39470-39473)")
    cli = p.parse_args()

    plan = json.load(open(cli.plan))
    print(f"{len(plan)} job(s) in {cli.plan}:\n")

    job_ids = []
    for cfg in plan:
        name = job_name(cfg)
        script = default_sbatch(cfg)
        exclude = [f"--exclude={cli.exclude}"] if cli.exclude else []
        cmd = ["sbatch", "--parsable", f"--job-name={name}", *exclude, script, *cfg["args"]]
        print(" ".join(cmd))
        if cli.submit:
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"  FAILED: {proc.stderr.strip()}", file=sys.stderr)
                continue
            job_id = proc.stdout.strip()
            job_ids.append(job_id)
            print(f"  -> job {job_id}")

    if cli.submit:
        print(f"\nsubmitted {len(job_ids)}/{len(plan)} jobs: {','.join(job_ids)}")
        print(f"watch with: squeue -u $USER -j {','.join(job_ids)}")
    else:
        print("\n(dry run - pass --submit to actually queue these)")


if __name__ == "__main__":
    main()
