import numpy as np
import pandas as pd
import pytest

from analyze import pareto, scaling_fit


def test_scaling_fit_recovers_exponent():
    rng = np.random.default_rng(0)
    rows = []
    for n in (5000, 12500, 25000, 50000):
        for s in range(5):
            rows.append({"model": "ResNet18", "fraction": n / 50000, "n_train": n,
                         "train_time_s": 0.004 * n ** 1.0 * rng.lognormal(0, 0.01)})
    fit = scaling_fit(pd.DataFrame(rows), "train_time_s").iloc[0]
    assert fit.exponent_b == pytest.approx(1.0, abs=0.02)
    assert fit.ci95_low < 1.0 < fit.ci95_high
    assert fit.r2 > 0.99


def test_pareto_front():
    pts = [(1.0, 60, "a"), (2.0, 80, "b"), (3.0, 75, "c"), (5.0, 90, "d")]
    assert [p[2] for p in pareto(pts)] == ["a", "b", "d"]
