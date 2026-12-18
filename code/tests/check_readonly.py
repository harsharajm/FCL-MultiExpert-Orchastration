"""
Proves the evaluation harness is read-only: the smoke run of this code must train
exactly like the untouched baseline copy.

    python tests/check_readonly.py [--baseline ~/pytorch]

Compares every "Epoch ... Loss" and "RESULT" line (losses to 6 decimals, accuracies to 4),
then checks the metrics JSON against those RESULT lines.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(code_root, out_dir=None):
    cmd = [sys.executable, os.path.join(HERE, "tests", "smoke_run.py"), "--code_root", code_root]
    if out_dir:
        cmd += ["--out_dir", out_dir]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-3000:])
        print(proc.stderr[-3000:])
        raise SystemExit(f"smoke run failed for {code_root}")
    return proc.stdout.splitlines()


def training_lines(lines):
    return [l for l in lines if l.startswith("Epoch ") or l.startswith("RESULT ")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", default=os.path.expanduser("~/pytorch"))
    cli = p.parse_args()

    out_dir = tempfile.mkdtemp(prefix="m0_smoke_")
    base = run(cli.baseline)
    new = run(HERE, out_dir)

    a, b = training_lines(base), training_lines(new)
    assert len(a) > 0, "baseline produced no training output"
    if a != b:
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                print(f"first difference at line {i}:\n  baseline: {x}\n  new:      {y}")
                break
        raise SystemExit(f"FAIL: training differs ({len(a)} vs {len(b)} lines)")
    print(f"PASS training identical: {len(a)} Epoch/RESULT lines match the baseline")

    report = json.load(open(os.path.join(out_dir, "smoke.json")))
    results = [l for l in new if l.startswith("RESULT ")]
    last_mask = float(results[-1].rsplit("accuracy_mask ", 1)[1])
    last = report["system"]["last"]["mean"]
    assert abs(last - 100 * last_mask) < 0.01, (last, last_mask)
    assert abs(report["trace"][-1]["accuracy_mask"] - 100 * last_mask) < 0.01  # RESULT prints 4 decimals
    assert abs(report["transfer"]["own_vs_other_gap"]) < 1e-9, "one global model -> zero signed gap"
    assert report["system"]["last"]["std"] < 1e-9
    print(f"PASS metrics JSON consistent with RESULT lines (Last {last:.2f})")

    for line in new:
        if line.startswith(("TASKACC", "SUMMARY", "METRICS")):
            print("  " + line)


if __name__ == "__main__":
    main()
