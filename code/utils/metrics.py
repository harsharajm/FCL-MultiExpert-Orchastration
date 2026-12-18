"""
Continual + federated evaluation metrics for classification.

This is the metric tower of the sister project (DecentralAutonomousDriving/OBJ_DET,
EVAL_PIPELINE_DETECTION.md section 9) ported from detection mAP to classification
accuracy, plus the MultiFCL paper's own Last / Avg / F so numbers stay comparable
with its tables.

Everything here is read-only bookkeeping over per-class (correct, total) test counts.
Nothing in this module may feed back into training - evaluation changes what we
conclude, never a weight or a hyperparameter.

It is written for K separate client models from the start. The centralized baseline
simply records the same global-model counts for every client; the gossip method will
record each client's own model.

Notation (NOVELTY_PLAN.md section 8):
  a[i][t][j]  macro accuracy of client i's model after task t on task j's classes (j <= t)
  acc_all[i][t]  micro accuracy on all classes seen up to task t (what the paper calls Acc)
All reported values are percentages.
"""

import json
import math
import warnings

import numpy as np


def _pct(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else 100.0 * x


def _macro(correct, total, classes):
    """Mean per-class accuracy over `classes` that have test samples. NaN if none do."""
    accs = [correct[c] / total[c] for c in classes if total[c] > 0]
    return float(np.mean(accs)) if accs else float("nan")


def _micro(correct, total, classes):
    """Pooled accuracy over all test samples of `classes`. NaN if there are none."""
    classes = list(classes)
    n = int(np.sum(total[classes])) if classes else 0
    return float(np.sum(correct[classes]) / n) if n > 0 else float("nan")


def _spread(values):
    """Layer D: a mean hides a collapsed client, so always report the distribution."""
    v = np.array([x for x in values if x is not None and not math.isnan(x)], dtype=float)
    if v.size == 0:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    return {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()),
            "max": float(v.max()), "n": int(v.size)}


def _clean(obj):
    """JSON-safe copy: numpy -> python, NaN -> None."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if math.isnan(f) else f
    return obj


class FCLMetrics:
    """
    task_classes:        list (length T) of class-id lists, in task order.
    client_class_counts: array [K, C] - training samples of each class each client held,
                         summed over all tasks. Defines each client's "own distribution"
                         for the cross-client transfer matrix (Layer E).
    """

    def __init__(self, task_classes, client_class_counts):
        self.task_classes = [list(map(int, cls)) for cls in task_classes]
        self.counts = np.asarray(client_class_counts, dtype=float)
        self.num_clients, self.num_labels = self.counts.shape
        # history[i][t] = (correct[C], total[C]) of client i's model after task t
        self.history = [dict() for _ in range(self.num_clients)]
        self.trace = []

    # ------------------------------------------------------------------ recording

    def record_task_end(self, task_index, client_index, class_correct, class_total):
        """Per-class test counts of client i's model after its last round of task t."""
        self.history[client_index][task_index] = (
            np.asarray(class_correct, dtype=float).copy(),
            np.asarray(class_total, dtype=float).copy(),
        )

    def record_round(self, **fields):
        """One row of the per-round trace (accuracy curves, accuracy vs bytes)."""
        self.trace.append(dict(fields))

    def state_dict(self):
        return {"history": self.history, "trace": self.trace}

    def load_state_dict(self, state):
        self.history = state["history"]
        self.trace = state["trace"]

    # ------------------------------------------------------------------ derived

    def _seen(self, t):
        return [c for j in range(t + 1) for c in self.task_classes[j]]

    def task_matrix(self, i):
        """a[t][j] for client i: macro accuracy on task j's classes after task t (NaN for j > t)."""
        tasks = sorted(self.history[i])
        T = len(self.task_classes)
        a = np.full((T, T), np.nan)
        for t in tasks:
            correct, total = self.history[i][t]
            for j in range(t + 1):
                a[t, j] = _macro(correct, total, self.task_classes[j])
        return a

    def client_summary(self, i):
        tasks = sorted(self.history[i])
        if not tasks:
            return None
        last_t = tasks[-1]
        a = self.task_matrix(i)

        acc_all = {t: _micro(*self.history[i][t], self._seen(t)) for t in tasks}
        acc_all_macro = {t: _macro(*self.history[i][t], self._seen(t)) for t in tasks}

        # Forgetting (always >= 0) and BWT (signed - the only one that can show gossip
        # *improving* an old task). Both over tasks that have a later history entry.
        old = [j for j in tasks if j < last_t]
        forgetting = [np.nanmax(a[j:last_t + 1, j]) - a[last_t, j] for j in old]
        bwt = [a[last_t, j] - a[j, j] for j in old]

        return {
            "tasks_recorded": len(tasks),
            "last": acc_all[last_t],
            "last_macro": acc_all_macro[last_t],
            "avg": float(np.mean([acc_all[t] for t in tasks])),
            # The paper's F: "difference in accuracy between the first task and the final
            # task". Read as overall accuracy after task 1 minus after task T - an inference
            # that reproduces the paper's CUB number (NOVELTY_PLAN.md section 3).
            "f_paper": acc_all[tasks[0]] - acc_all[last_t],
            "forgetting": float(np.mean(forgetting)) if forgetting else float("nan"),
            "bwt": float(np.mean(bwt)) if bwt else float("nan"),
            "acc_all_per_task": [acc_all[t] for t in tasks],
            "task_matrix": a,
        }

    def transfer(self):
        """
        Layer E. M[i][j] = accuracy of client i's final model on client j's own label
        distribution (per-class test accuracy weighted by j's training class proportions).

        For a single global model all rows are identical, so the own-vs-other gap is 0 by
        construction - the question for a decentralized method is whether its rows reach
        the centralized row, not whether its gap is small.
        """
        finals = {}
        for i in range(self.num_clients):
            if self.history[i]:
                finals[i] = self.history[i][max(self.history[i])]
        if not finals:
            return None

        last_t = max(max(h) for h in self.history if h)
        evaluable = [c for c in self._seen(last_t)
                     if all(finals[i][1][c] > 0 for i in finals)]

        K = self.num_clients
        M = np.full((K, K), np.nan)
        for j in range(K):
            w = self.counts[j, evaluable]
            if w.sum() <= 0:
                continue
            p = w / w.sum()
            for i, (correct, total) in finals.items():
                acc = correct[evaluable] / total[evaluable]
                M[i, j] = float(np.dot(p, acc))

        off = ~np.eye(K, dtype=bool)
        gaps = []
        for i in range(K):
            others = M[i, off[i]]
            if not math.isnan(M[i, i]) and np.any(~np.isnan(others)):
                gaps.append(M[i, i] - np.nanmean(others))

        # E': accuracy on classes the client never had a single training sample of -
        # the purest measure of what communication delivered.
        never_seen = {}
        for i, (correct, total) in finals.items():
            classes = [c for c in evaluable if self.counts[i, c] == 0]
            never_seen[i] = {"acc": _micro(correct, total, classes),
                             "num_classes": len(classes),
                             "num_test": int(np.sum(total[classes])) if classes else 0}

        return {
            "matrix": M,
            "global_cross_client": float(np.nanmean(M[off])) if np.any(~np.isnan(M[off])) else float("nan"),
            "own_vs_other_gap": float(np.mean(gaps)) if gaps else float("nan"),
            "own_vs_other_gap_abs": float(np.mean(np.abs(gaps))) if gaps else float("nan"),
            "never_seen": never_seen,
            "num_evaluable_classes": len(evaluable),
        }

    def summary(self):
        per_client = {i: self.client_summary(i) for i in range(self.num_clients)}
        present = {i: s for i, s in per_client.items() if s is not None}
        keys = ["last", "last_macro", "avg", "f_paper", "forgetting", "bwt"]

        system = {k: _spread([s[k] for s in present.values()]) for k in keys}
        tr = self.transfer()
        if tr is not None:
            system["global_cross_client"] = tr["global_cross_client"]
            system["own_vs_other_gap"] = tr["own_vs_other_gap"]
            system["own_vs_other_gap_abs"] = tr["own_vs_other_gap_abs"]
            system["never_seen_acc"] = _spread([v["acc"] for v in tr["never_seen"].values()])

        # Layer D per-task view: a[t][j] averaged over clients (upper triangle stays NaN).
        if present:
            mats = np.stack([s["task_matrix"] for s in present.values()])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                system["task_matrix_mean"] = np.nanmean(mats, axis=0)

        return {"per_client": per_client, "system": system, "transfer": tr}

    # ------------------------------------------------------------------ output

    def report(self):
        """Percentages, JSON-ready."""
        s = self.summary()

        def pct_spread(d):
            return {k: (_pct(v) if k in ("mean", "std", "min", "max") else v) for k, v in d.items()}

        out = {"system": {}, "per_client": {}, "transfer": None, "trace": self.trace,
               "task_classes": self.task_classes,
               "client_class_counts": self.counts.astype(int)}
        for k, v in s["system"].items():
            if isinstance(v, dict):
                out["system"][k] = pct_spread(v)
            elif isinstance(v, np.ndarray):
                out["system"][k] = 100.0 * v
            else:
                out["system"][k] = _pct(v)
        for i, c in s["per_client"].items():
            if c is None:
                out["per_client"][i] = None
                continue
            out["per_client"][i] = {
                k: (100.0 * np.asarray(v) if k in ("task_matrix", "acc_all_per_task")
                    else (_pct(v) if k != "tasks_recorded" else v))
                for k, v in c.items()
            }
        if s["transfer"] is not None:
            tr = s["transfer"]
            out["transfer"] = {
                "matrix": 100.0 * tr["matrix"],
                "global_cross_client": _pct(tr["global_cross_client"]),
                "own_vs_other_gap": _pct(tr["own_vs_other_gap"]),
                "own_vs_other_gap_abs": _pct(tr["own_vs_other_gap_abs"]),
                "never_seen": {i: {**v, "acc": _pct(v["acc"])} for i, v in tr["never_seen"].items()},
                "num_evaluable_classes": tr["num_evaluable_classes"],
            }
        return _clean(out)

    def headline(self):
        """One printable line with the numbers that go in tables."""
        r = self.report()["system"]

        def fmt(key):
            v = r.get(key)
            if isinstance(v, dict):
                if v["mean"] is None:
                    return f"{key} n/a"
                return f"{key} {v['mean']:.2f}±{v['std']:.2f} [{v['min']:.2f},{v['max']:.2f}]"
            return f"{key} n/a" if v is None else f"{key} {v:.2f}"

        return " | ".join(fmt(k) for k in ["last", "avg", "f_paper", "forgetting", "bwt",
                                            "global_cross_client", "own_vs_other_gap",
                                            "never_seen_acc"])

    def save(self, path, extra=None):
        payload = self.report()
        if extra:
            payload["run"] = _clean(extra)
        with open(path, "w") as f:
            json.dump(payload, f, indent=1)
