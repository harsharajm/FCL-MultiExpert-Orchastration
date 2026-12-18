"""
Seed-averaged table from metrics JSONs (utils/metrics.py output).

    python scripts/summarize_runs.py results/runs/*.json

Runs are grouped by file name with the trailing `_seed<N>` removed. Each cell is
mean ± std over seeds of the system-level (client-mean) value, with the seed count
printed - one seed reported to two decimals is not a result.
"""

import json
import re
import sys
from collections import defaultdict

import numpy as np

COLUMNS = [
    ("Last", ("system", "last", "mean")),
    ("Avg", ("system", "avg", "mean")),
    ("F_paper", ("system", "f_paper", "mean")),
    ("Forgetting", ("system", "forgetting", "mean")),
    ("BWT", ("system", "bwt", "mean")),
    ("Client std (Last)", ("system", "last", "std")),
    ("Global cross-client", ("system", "global_cross_client")),
    ("Never-seen acc", ("system", "never_seen_acc", "mean")),
    ("MB sent / client", None),
]


def dig(d, path):
    for k in path:
        if d is None:
            return None
        d = d.get(k)
    return d


def traffic_mb(report):
    trace = report.get("trace") or []
    run = report.get("run") or {}
    if not trace or not run.get("num_clients"):
        return None
    last = trace[-1]
    return (last.get("bytes_up", 0) + last.get("bytes_down", 0)) / run["num_clients"] / 1e6


def main(paths):
    groups = defaultdict(list)
    for p in paths:
        name = re.sub(r"\.json$", "", p.rsplit("/", 1)[-1])
        groups[re.sub(r"_seed\d+$", "", name)].append(json.load(open(p)))

    header = ["run", "seeds"] + [c for c, _ in COLUMNS]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for name, reports in sorted(groups.items()):
        cells = []
        for col, path in COLUMNS:
            vals = [traffic_mb(r) if path is None else dig(r, path) for r in reports]
            vals = [v for v in vals if v is not None]
            if not vals:
                cells.append("n/a")
            elif len(vals) == 1:
                cells.append(f"{vals[0]:.2f}")
            else:
                cells.append(f"{np.mean(vals):.2f} ± {np.std(vals):.2f}")
        print(f"| {name} | {len(reports)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
