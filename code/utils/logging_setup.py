"""
Ties a run's console output to its metrics JSON by construction, instead of by whatever
name got typed into `sbatch --job-name`.

SLURM's own %x_%j.out/.err are named from the job name I pass at submit time - a short
label I choose by hand, disconnected from the actual config. That was fine for one sweep
(b0_s42, fc_s42) but does not scale once M2+ adds aggregator / topology / fanout / gossip
steps / participation: hand-typed short names collide or stop being self-describing, and
the only way back to "what was this log" becomes cross-referencing a SLURM job id against
memory or sacct.

Fix: the run itself writes results/logs/<run_tag>.log, where run_tag() is the exact
function that names the metrics JSON. Log and JSON share a filename stem by construction,
so `ls results/logs/ results/runs/` alone shows the pairing - no lookup table needed.
SLURM's %x_%j.out/.err are kept as a secondary crash log (useful if the run dies before
this file opens), but this file is the one to grep.
"""

import os
import sys
import traceback
from contextlib import contextmanager


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()

    def isatty(self):
        return False


@contextmanager
def tagged_log(path, header_lines):
    """
    Duplicates stdout/stderr into `path` for the life of the block, after writing
    `header_lines` (the resolved config) as the file's first lines. An exception inside
    the block is written to the log, with the run tagged FAILED, before it propagates -
    a crash is not silently missing from the self-described log.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    f = open(path, "w")
    try:
        for line in header_lines:
            f.write(line + "\n")
        f.write("-" * 60 + "\n")
        f.flush()

        real_out, real_err = sys.stdout, sys.stderr
        sys.stdout = _Tee(real_out, f)
        sys.stderr = _Tee(real_err, f)
        try:
            yield
        except BaseException:
            f.write("-" * 60 + "\nFAILED\n")
            traceback.print_exc(file=f)
            raise
        finally:
            sys.stdout, sys.stderr = real_out, real_err
    finally:
        f.close()
