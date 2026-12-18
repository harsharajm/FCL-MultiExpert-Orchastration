"""
scripts/build_log_index.py on fabricated .out/.json pairs, including the case that broke
the first version: a resumed run's trace is identical to its unresumed twin's, so length-
blind accuracy matching silently picks the wrong file (see the module docstring).

    python tests/test_log_index.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.build_log_index import match, result_accuracies  # noqa: E402


def write(path, lines):
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def test_checkpoint_path_resolves_resumed_run_to_two_files():
    with tempfile.TemporaryDirectory() as d:
        ckpt = os.path.join(d, "results", "ckpt", "run_seed42_task0.pt")

        original = os.path.join(d, "original.out")
        write(original, [
            "RESULT task 0 round 4: accuracy 0.9000, accuracy_mask 0.9000",
            f"CHECKPOINT saved to {ckpt}",
            "RESULT task 1 round 4: accuracy 0.8000, accuracy_mask 0.8000",
        ])
        resumed = os.path.join(d, "resumed.out")
        write(resumed, [
            f"RESUMED from {ckpt} (after task 1)",
            "RESULT task 1 round 4: accuracy 0.8000, accuracy_mask 0.8000",
        ])
        out_files = [original, resumed]
        out_cache = {f: result_accuracies(f) for f in out_files}

        run = {"resume_task0": "results/ckpt/run_seed42_task0.pt"}
        how, files = match("tag", run, out_files, out_cache, trace_accs=[0.90, 0.80])

        assert "exact" in how, how
        assert files == ["original.out (task 0)", "resumed.out (resumed, tasks 1+)"], files


def test_two_runs_with_identical_traces_are_not_confused():
    """The bug this file exists to catch: without the checkpoint-path match, a resumed
    run's 2-entry trace is a subsequence of the unresumed twin's 2-entry trace, and a
    length-blind comparison would call that a match."""
    with tempfile.TemporaryDirectory() as d:
        unresumed = os.path.join(d, "unresumed.out")
        write(unresumed, [
            "RESULT task 0 round 4: accuracy 0.9000, accuracy_mask 0.9000",
            "RESULT task 1 round 4: accuracy 0.8000, accuracy_mask 0.8000",
        ])
        out_files = [unresumed]
        out_cache = {f: result_accuracies(f) for f in out_files}

        # a resumed run's own trace also has 2 entries (checkpoint restores task 0's),
        # but its own .out only ever printed 1 RESULT line
        resumed_run = {"resume_task0": "results/ckpt/nonexistent_task0.pt"}
        how, files = match("tag", resumed_run, out_files, out_cache, trace_accs=[0.90, 0.80])
        assert files == [], (how, files)  # no file claims to hold that checkpoint - correct silence

        # a plain run with the SAME 2-entry trace and no checkpoint falls back to accuracy
        # matching, which is fine here because it is exact-length against the real file
        plain_run = {}
        how, files = match("tag", plain_run, out_files, out_cache, trace_accs=[0.90, 0.80])
        assert files == ["unresumed.out"], (how, files)


def test_ambiguous_when_two_files_share_a_trace():
    with tempfile.TemporaryDirectory() as d:
        a = os.path.join(d, "a.out")
        b = os.path.join(d, "b.out")
        for p in (a, b):
            write(p, ["RESULT task 0 round 0: accuracy 0.5000, accuracy_mask 0.5000"])
        out_files = [a, b]
        out_cache = {f: result_accuracies(f) for f in out_files}

        how, files = match("tag", {}, out_files, out_cache, trace_accs=[0.50])
        assert "ambiguous" in how
        assert set(files) == {"a.out", "b.out"}


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
