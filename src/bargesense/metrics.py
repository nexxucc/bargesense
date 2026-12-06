"""False-stop rate, missed-interruption rate, F1, threshold choice and bootstrap intervals."""

from __future__ import annotations

import numpy as np

MAX_VAL_FSR = 0.10


def rates(is_interrupt: np.ndarray, stop: np.ndarray) -> dict:
    """Boolean arrays: gold interruption, and the system's decision to stop."""
    gold = np.asarray(is_interrupt, dtype=bool)
    stop = np.asarray(stop, dtype=bool)
    tp = int((gold & stop).sum())
    fp = int((~gold & stop).sum())
    fn = int((gold & ~stop).sum())
    negatives, positives = int((~gold).sum()), int(gold.sum())
    return {
        "false_stop": fp / negatives if negatives else float("nan"),
        "missed_interrupt": fn / positives if positives else float("nan"),
        "f1": 2 * tp / (2 * tp + fp + fn) if positives else float("nan"),
        "n_backchannel": negatives,
        "n_interruption": positives,
    }


def pick_setting(
    is_interrupt: np.ndarray, decisions: dict, max_fsr: float = MAX_VAL_FSR
) -> tuple[object, bool]:
    """Choose a setting on validation data.

    ``decisions`` maps a setting to its stop decisions. Among settings with FSR <= ``max_fsr``
    the lowest MIR wins; if none qualifies, the lowest FSR. Returns ``(setting, within_budget)``.
    """
    scored = {key: rates(is_interrupt, stop) for key, stop in decisions.items()}
    within = [k for k, r in scored.items() if r["false_stop"] <= max_fsr]
    if within:
        best = min(within, key=lambda k: (scored[k]["missed_interrupt"], scored[k]["false_stop"]))
        return best, True
    return min(scored, key=lambda k: (scored[k]["false_stop"], scored[k]["missed_interrupt"])), False


def threshold_candidates(scores: np.ndarray) -> np.ndarray:
    """Midpoints between observed scores, plus one value below and one above all of them."""
    values = np.unique(np.asarray(scores, dtype=float))
    mids = (values[:-1] + values[1:]) / 2
    return np.concatenate([[values[0] - 1e-6], mids, [values[-1] + 1e-6]])


def pick_threshold(is_interrupt: np.ndarray, scores: np.ndarray) -> tuple[float, bool]:
    """Threshold on ``score >= theta`` under the validation rule of :func:`pick_setting`."""
    scores = np.asarray(scores, dtype=float)
    decisions = {float(t): scores >= t for t in threshold_candidates(scores)}
    return pick_setting(is_interrupt, decisions)


def _group_indices(groups: np.ndarray) -> list[np.ndarray]:
    groups = np.asarray(groups)
    return [np.flatnonzero(groups == g) for g in np.unique(groups)]


def bootstrap_ci(
    is_interrupt: np.ndarray,
    stops: list[np.ndarray],
    groups: np.ndarray,
    other: list[np.ndarray] | None = None,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict:
    """95% intervals, resampling groups (speakers) rather than clips.

    ``stops`` holds one decision array per training seed; seeds are averaged inside each
    resample. With ``other``, the intervals are for the paired difference ``stops - other``.
    """
    gold = np.asarray(is_interrupt, dtype=bool)
    members = _group_indices(groups)
    rng = np.random.default_rng(seed)
    keys = ("false_stop", "missed_interrupt", "f1")

    def mean_rates(runs: list[np.ndarray], idx: np.ndarray) -> dict:
        each = [rates(gold[idx], np.asarray(s)[idx]) for s in runs]
        return {k: float(np.mean([r[k] for r in each])) for k in keys}

    samples = {k: [] for k in keys}
    for _ in range(n_resamples):
        idx = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        value = mean_rates(stops, idx)
        if other is not None:
            base = mean_rates(other, idx)
            value = {k: value[k] - base[k] for k in keys}
        for k in keys:
            samples[k].append(value[k])
    out = {}
    for k in keys:
        finite = np.asarray(samples[k])[np.isfinite(samples[k])]
        out[k] = (
            tuple(float(q) for q in np.percentile(finite, [2.5, 97.5]))
            if finite.size
            else (float("nan"), float("nan"))
        )
    return out
