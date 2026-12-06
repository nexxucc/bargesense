import numpy as np
import pytest

pytest.importorskip("bargesense.infer")

from bargesense import baselines, eval


def test_energy_rule_needs_a_continuous_run():
    quiet, loud = np.zeros(256), np.full(256, 0.5)
    audio = np.concatenate([loud, quiet, loud, loud, quiet]).astype(np.float32)
    assert baselines.energy_stops(audio, -30, 64)
    assert not baselines.energy_stops(audio, -30, 96)


def test_no_speech_never_stops_the_agent():
    score = np.array([np.nan, 0.9, 0.1])
    assert eval.model_stops(score, 0.0).tolist() == [False, True, True]
    theta, within = eval.calibrate(np.array([True, True, False]), score)
    assert within and eval.model_stops(score, theta).tolist() == [False, True, False]


def test_row_averages_seeds_and_marks_missing_rates():
    gold = np.array([False, False])
    row = eval.row_for("e", "s", 500, gold, [np.array([True, False]), np.array([False, False])],
                       501.0, "noise_only", [])  # fmt: skip
    assert row["false_stop"] == 0.25 and row["missed_interrupt"] == "NA" and row["f1"] == "NA"
