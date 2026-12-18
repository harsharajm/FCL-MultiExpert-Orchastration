"""
GossipMultiFCL (B1 local_only, G1 vanilla gossip) on the tiny CPU smoke run.

    python tests/check_gossip_baselines.py

Checks, in order:
1. B1 never moves a byte, for the whole run.
2. B1 evaluates each client separately: unlike B0 (client std forced to 0 by construction,
   tests/test_metrics.py::test_single_global_model_has_zero_gap), clients genuinely differ.
3. Full-mesh gossip (fanout = K-1) collapses all clients to the exact same state after one
   round - a closed-form special case of averaging with literally everyone, so it is worth
   asserting exactly, not just "smaller than B1's spread".
4. Partial-fanout gossip (a client reads fewer than all peers) pulls clients together
   without full consensus: spread should shrink relative to B1, not vanish.
5. Bytes moved by G1 grow monotonically and scale with fanout, matching utils/gossip.py's
   round_bytes accounting.
6. main.py's --method MultiFCL / GossipMultiFCL dispatch (utils/dispatch.py) picks the
   right class.
"""

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = ["--num_tasks", "3", "--rd_global", "2"]  # smoke_run.py defaults; spelled out for clarity


def run(out_dir, *extra):
    cmd = [sys.executable, os.path.join(HERE, "tests", "smoke_run.py"),
          "--code_root", HERE, "--out_dir", out_dir, *extra]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-2000:], proc.stderr[-2000:])
        raise SystemExit(f"smoke run failed: {' '.join(extra)}")
    return proc.stdout.splitlines(), json.load(open(os.path.join(out_dir, "smoke.json")))


def main():
    tmp = tempfile.mkdtemp(prefix="m2_gossip_")

    # 1 + 2: local_only
    _, b1 = run(os.path.join(tmp, "b1"), "--method", "GossipMultiFCL", "--gossip_mode", "local_only")
    bytes_seen = {(t["bytes_up"], t["bytes_down"]) for t in b1["trace"]}
    assert bytes_seen == {(0, 0)}, f"B1 moved bytes: {bytes_seen}"
    print("PASS B1 (local_only): zero bytes for the whole run")

    # "Last" alone is too coarse a signal here: on this tiny synthetic set (12 classes,
    # 10 test images/class) accuracy is quantized to multiples of 1/N, so independent
    # clients can coincidentally land on the exact same value (observed: all 4 tied at
    # 8.33%) despite genuinely different models. "avg" aggregates over every task and
    # round, which is not vulnerable to that coincidence, and own_vs_other_gap comes from
    # a completely different computation path (the transfer matrix, not acc_history).
    b1_avg_std = b1["system"]["avg"]["std"]
    b1_gap = b1["transfer"]["own_vs_other_gap"]
    assert b1_avg_std > 0, "clients should NOT all follow the same accuracy trajectory with zero communication"
    assert b1_gap != 0, "own-vs-other gap should be nonzero when clients hold different models"
    print(f"PASS B1: per-client evaluation is real (avg std = {b1_avg_std:.2f}, "
          f"own_vs_other_gap = {b1_gap:.2f}; B0's are forced to 0 by construction)")

    # 3: full mesh -> exact consensus
    lines, g1_full = run(os.path.join(tmp, "g1_full"), "--method", "GossipMultiFCL",
                         "--gossip_mode", "vanilla", "--gossip_fanout", "3", "--gossip_steps", "1")
    stds = [t["accuracy_mask_std"] for t in g1_full["trace"]]
    assert all(s == 0.0 for s in stds), f"fanout=K-1 should force exact consensus every round: {stds}"
    print("PASS G1 fanout=K-1: exact consensus (std=0.0) from the first round")

    # 4: partial fanout -> pulled together, not collapsed. Same "avg" choice as above.
    _, g1_partial = run(os.path.join(tmp, "g1_partial"), "--method", "GossipMultiFCL",
                        "--gossip_mode", "vanilla", "--gossip_fanout", "1", "--gossip_steps", "1")
    g1_avg_std = g1_partial["system"]["avg"]["std"]
    assert 0 < g1_avg_std < b1_avg_std, (
        f"fanout=1 gossip should shrink spread vs local_only without collapsing it: "
        f"B1={b1_avg_std:.3f}, G1(fanout=1)={g1_avg_std:.3f}"
    )
    print(f"PASS G1 fanout=1: spread shrinks vs B1 but does not collapse "
          f"({b1_avg_std:.2f} -> {g1_avg_std:.2f})")

    # 5: bytes
    trace = g1_full["trace"]
    ups = [t["bytes_up"] for t in trace]
    assert ups == sorted(ups) and ups[0] > 0 and len(set(ups)) == len(ups), \
        f"bytes_up should grow strictly every round: {ups}"
    full_last = ups[-1]
    partial_last = g1_partial["trace"][-1]["bytes_up"]
    assert partial_last < full_last, "fanout=1 should move fewer bytes than fanout=K-1"
    print(f"PASS G1: bytes_up grows monotonically ({ups}) and scales with fanout "
          f"(fanout1={partial_last} < fanout3={full_last})")

    # 6: dispatch
    _, b0 = run(os.path.join(tmp, "b0"), "--method", "MultiFCL")
    assert b0["system"]["last"]["std"] == 0.0, "B0 dispatch should still give one shared model"
    assert "run" in b0 and b0["run"]["method"] == "MultiFCL (centralized, FedAvg server)"
    print("PASS dispatch: --method MultiFCL still resolves to the centralized class")


if __name__ == "__main__":
    main()
