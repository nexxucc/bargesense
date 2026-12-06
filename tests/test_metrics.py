import numpy as np

from bargesense import metrics

GOLD = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=bool)


def test_rates_on_toy_data():
    stop = np.array([1, 1, 1, 0, 1, 0, 0, 0], dtype=bool)
    r = metrics.rates(GOLD, stop)
    assert (r["false_stop"], r["missed_interrupt"], r["f1"]) == (0.25, 0.25, 0.75)


def test_threshold_respects_false_stop_budget():
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.75, 0.1, 0.1, 0.1])
    theta, within = metrics.pick_threshold(GOLD, scores)
    r = metrics.rates(GOLD, scores >= theta)
    assert within and r["false_stop"] <= 0.10 and r["missed_interrupt"] == 0.5


def test_bootstrap_of_identical_systems_has_zero_difference():
    stop = GOLD.copy()
    groups = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    ci = metrics.bootstrap_ci(GOLD, [stop], groups, other=[stop], n_resamples=50)
    assert ci["false_stop"] == (0.0, 0.0)
