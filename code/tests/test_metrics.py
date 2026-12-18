"""
Hand-checked cases for utils/metrics.py. No torch needed.

    python tests/test_metrics.py
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.metrics import FCLMetrics  # noqa: E402

TASKS = [[0, 1], [2, 3], [4, 5]]
TOTAL = np.full(6, 10.0)


def close(a, b, tol=1e-6):
    assert a is not None and b is not None, (a, b)
    assert abs(a - b) < tol, (a, b)


def correct(*vals):
    c = np.zeros(6)
    c[: len(vals)] = vals
    return c


def two_client_case():
    # client 0 trains classes {0, 2, 4}; client 1 trains {1, 3, 5} with uneven counts
    counts = np.array([[10, 0, 10, 0, 10, 0],
                       [0, 5, 0, 5, 0, 20]])
    m = FCLMetrics(TASKS, counts)
    # client 0 forgets steadily
    m.record_task_end(0, 0, correct(9, 7), TOTAL)
    m.record_task_end(1, 0, correct(8, 6, 9, 9), TOTAL)
    m.record_task_end(2, 0, correct(7, 5, 8, 8, 10, 8), TOTAL)
    # client 1 improves on old tasks (positive backward transfer)
    m.record_task_end(0, 1, correct(5, 5), TOTAL)
    m.record_task_end(1, 1, correct(6, 6, 8, 8), TOTAL)
    m.record_task_end(2, 1, correct(7, 7, 9, 9, 6, 6), TOTAL)
    return m


def test_continual_metrics():
    s = two_client_case().summary()["per_client"]

    c0 = s[0]
    close(c0["last"], 46 / 60)
    close(c0["avg"], (0.8 + 0.8 + 46 / 60) / 3)
    close(c0["f_paper"], 0.8 - 46 / 60)
    close(c0["forgetting"], ((0.8 - 0.6) + (0.9 - 0.8)) / 2)
    close(c0["bwt"], ((0.6 - 0.8) + (0.8 - 0.9)) / 2)

    c1 = s[1]
    close(c1["forgetting"], 0.0)
    close(c1["bwt"], ((0.7 - 0.5) + (0.9 - 0.8)) / 2)
    assert c1["bwt"] > 0, "BWT must be able to go positive"

    a = c0["task_matrix"]
    close(a[2, 2], 0.9)
    assert math.isnan(a[0, 1]), "upper triangle is undefined"


def test_transfer_and_never_seen():
    tr = two_client_case().summary()["transfer"]
    M = tr["matrix"]
    close(M[0, 0], (0.7 + 0.8 + 1.0) / 3)
    close(M[0, 1], 0.5 / 6 + 0.8 / 6 + 0.8 * 2 / 3)
    close(M[1, 0], (0.7 + 0.9 + 0.6) / 3)
    close(M[1, 1], 0.7 / 6 + 0.9 / 6 + 0.6 * 2 / 3)
    close(tr["global_cross_client"], (M[0, 1] + M[1, 0]) / 2)
    gaps = [M[0, 0] - M[0, 1], M[1, 1] - M[1, 0]]
    close(tr["own_vs_other_gap"], np.mean(gaps))
    close(tr["own_vs_other_gap_abs"], np.mean(np.abs(gaps)))
    close(tr["never_seen"][0]["acc"], (5 + 8 + 8) / 30)
    close(tr["never_seen"][1]["acc"], (7 + 9 + 6) / 30)
    assert tr["never_seen"][0]["num_classes"] == 3


def test_single_global_model_has_zero_gap():
    # Centralized MultiFCL: every client holds the same model, so rows of M are identical.
    counts = np.array([[10, 0, 3, 0, 1, 0], [0, 5, 0, 5, 0, 20], [1, 1, 1, 1, 1, 1]])
    m = FCLMetrics(TASKS, counts)
    per_task = [correct(9, 7), correct(8, 6, 9, 9), correct(7, 5, 8, 8, 10, 8)]
    for t, c in enumerate(per_task):
        for i in range(3):
            m.record_task_end(t, i, c, TOTAL)
    s = m.summary()
    close(s["transfer"]["own_vs_other_gap"], 0.0)
    close(s["system"]["last"]["std"], 0.0)


def test_report_is_json_and_percent():
    import json
    m = two_client_case()
    rep = m.report()
    json.dumps(rep)  # no NaN / numpy left
    close(rep["per_client"]["0"]["last"], 100 * 46 / 60)
    assert rep["per_client"]["0"]["task_matrix"][0][1] is None
    assert "last" in m.headline()


def test_partial_run():
    # a run that stopped after 2 of 3 tasks still summarizes
    m = FCLMetrics(TASKS, np.ones((1, 6)))
    m.record_task_end(0, 0, correct(9, 7), TOTAL)
    m.record_task_end(1, 0, correct(8, 6, 9, 9), TOTAL)
    c = m.summary()["per_client"][0]
    assert c["tasks_recorded"] == 2
    close(c["last"], 32 / 40)
    close(c["forgetting"], 0.8 - 0.7)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
