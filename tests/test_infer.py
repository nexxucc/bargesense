import numpy as np
import pytest
import torch

infer = pytest.importorskip("bargesense.infer")

from bargesense import scoring
from bargesense.baselines import silero_decision
from bargesense.features import DEFAULTS
from bargesense.model import build_model


@pytest.mark.parametrize("audio", [np.zeros(8000), np.zeros(0), np.zeros(100)])
def test_silence_and_empty_input_is_no_speech(audio):
    assert infer.Detector().predict(audio.astype(np.float32), 8000)["label"] == "no_speech"
    assert silero_decision(audio.astype(np.float32), 8000)["label"] == "no_speech"


def test_white_noise_is_no_speech():
    noise = 0.1 * np.random.default_rng(0).standard_normal(16000).astype(np.float32)
    assert infer.Detector().predict(noise, 8000)["label"] == "no_speech"


@pytest.mark.parametrize("shape", [(16000, 2), (2, 16000)])
def test_int16_stereo_becomes_float_mono_8k(shape):
    audio = np.full(shape, np.iinfo(np.int16).min, dtype=np.int16)
    out = infer.normalise_audio(audio, 16000)
    assert out.dtype == np.float32 and out.ndim == 1 and out.size == 8000
    assert np.abs(out).max() <= 1.0


def test_stub_is_deterministic():
    audio = 0.3 * np.sin(np.arange(8000) * 0.2).astype(np.float32)
    first, second = (infer.Detector().predict(audio, 8000) for _ in range(2))
    assert first["label"] == second["label"] and first["p_interrupt"] == second["p_interrupt"]


def test_batched_scores_match_the_detector(tmp_path, monkeypatch):
    torch.manual_seed(0)
    config = {**DEFAULTS, "mean": [0.0] * 40, "std": [1.0] * 40}
    model = build_model(config).eval()
    path = tmp_path / "m.pt"
    torch.save(
        {"state_dict": model.state_dict(), "config": config, "threshold": 0.5, "window_ms": 400},
        path,
    )
    # pretend the gate found speech from sample 800 to 2400
    segments = [{"start": 800, "end": 2400}]
    monkeypatch.setattr(infer, "speech_segments", lambda *a, **k: segments)
    monkeypatch.setattr("bargesense.baselines.speech_segments", lambda *a, **k: segments)
    audio = 0.1 * np.random.default_rng(1).standard_normal(3000).astype(np.float32)
    expected = infer.Detector(str(path)).predict(audio, 8000, window_ms=400)["p_interrupt"]
    got = scoring.scores(model, config, scoring.gate_all([audio]), 400)
    assert got[0] == pytest.approx(expected, abs=1e-6)
