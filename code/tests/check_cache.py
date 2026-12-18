"""
Checks the feature cache and the task-1 checkpoint on the tiny smoke run (CPU, ~30 s).

    python tests/check_cache.py

1. With adapter dropout 0, a cached run must train like an uncached one: every RESULT
   accuracy identical and every Epoch loss within 1e-5 (features computed in a different
   batch round differently in the last bit). That proves the cache feeds the same
   features, in the same batches, to the same code.
2. Resuming from a task-1 checkpoint must continue exactly like the run that wrote it.
3. With the default dropout (0.1) the cached run is expected to differ slightly - the
   cache has no adapter dropout during head training. This is reported, not asserted;
   the real-data check is the cluster comparison against M0.
"""

import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# stronger than the default smoke config so the tiny model actually learns something
BASE = ["--ep_local", "3", "--lr_local_fc", "0.03"]


def run(*extra):
    cmd = [sys.executable, os.path.join(HERE, "tests", "smoke_run.py"), "--code_root", HERE, *BASE, *extra]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-2000:], proc.stderr[-2000:])
        raise SystemExit(f"smoke run failed: {' '.join(extra)}")
    return proc.stdout.splitlines()


def training(lines, after_task0=False):
    out = [l for l in lines if l.startswith(("Epoch ", "RESULT "))]
    if after_task0:
        out = out[task0_end(out):]
    return out


def task0_end(lines):
    """Index just past the last task-0 line (the checkpoint / cache point)."""
    return max(i for i, l in enumerate(lines) if l.startswith("RESULT task 0 ")) + 1


def loss(line):
    return float(line.split("Loss: ")[1].split(",")[0])


def compare(name, a, b, loss_tol=0.0):
    """RESULT lines must match exactly; Epoch losses within loss_tol."""
    assert a, f"{name}: no training output"
    if len(a) != len(b):
        raise SystemExit(f"FAIL {name}: {len(a)} vs {len(b)} lines")
    worst = 0.0
    for i, (x, y) in enumerate(zip(a, b)):
        if x.startswith("Epoch") and y.startswith("Epoch"):
            worst = max(worst, abs(loss(x) - loss(y)))
            if abs(loss(x) - loss(y)) <= loss_tol:
                continue
        if x != y:
            raise SystemExit(f"FAIL {name}: line {i}\n  {x}\n  {y}")
    print(f"PASS {name}: {len(a)} lines, accuracies identical, max loss diff {worst:.1e}")


def main():
    tmp = tempfile.mkdtemp(prefix="m1_cache_")
    ckpt = os.path.join(tmp, "task0.pt")

    # 1. The cache computes each image's features in a different batch than training does,
    #    so float rounding can move a printed 6-decimal loss by 1e-6. Anything real would be
    #    orders of magnitude larger.
    uncached = run("--adapter_dropout", "0")
    cached = run("--adapter_dropout", "0", "--feature_cache", "1", "--save_task0", ckpt)
    assert any(l.startswith("CACHE built") for l in cached), "cache was not built"
    compare("cache matches uncached (dropout 0)", training(uncached), training(cached), loss_tol=1e-5)

    # 2. Same features, same RNG state: resuming must be exact, no tolerance.
    resumed = run("--adapter_dropout", "0", "--feature_cache", "1", "--resume_task0", ckpt)
    assert any(l.startswith("RESUMED") for l in resumed)
    compare("resume from task-1 checkpoint", training(cached, after_task0=True), training(resumed))

    bad = subprocess.run([sys.executable, os.path.join(HERE, "tests", "smoke_run.py"), "--code_root", HERE,
                          *BASE, "--adapter_dropout", "0", "--seed", "1", "--resume_task0", ckpt],
                         capture_output=True, text=True)
    assert bad.returncode != 0 and "different config" in bad.stderr, "config mismatch not caught"
    print("PASS checkpoint with a different config is refused")

    # 3. Default dropout: task 0 is untouched (no cache yet); later tasks differ because
    #    cached features carry no adapter dropout. Reported, not asserted.
    a, b = training(run()), training(run("--feature_cache", "1"))
    k = task0_end(a)
    compare("task 0 unchanged with dropout 0.1", a[:k], b[:k])
    diffs = [abs(loss(x) - loss(y)) for x, y in zip(a[k:], b[k:]) if x.startswith("Epoch")]
    acc = lambda l: float(l.rsplit("accuracy_mask ", 1)[1])
    final = (acc([l for l in a if l.startswith("RESULT")][-1]), acc([l for l in b if l.startswith("RESULT")][-1]))
    print(f"INFO dropout 0.1, tasks after the first: epoch-loss |diff| max {max(diffs):.1e}, "
          f"mean {sum(diffs) / len(diffs):.1e}; final accuracy {final[0]:.4f} uncached vs {final[1]:.4f} cached")


if __name__ == "__main__":
    main()
