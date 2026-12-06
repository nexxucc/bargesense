import numpy as np
import torch

from bargesense.data import augment
from bargesense.features import log_mel
from bargesense.model import build_model


def test_feature_shape_and_model_logit_for_every_window():
    model = build_model().eval()
    for window_ms in (200, 500, 1000):
        feats = log_mel(torch.zeros(8 * window_ms))
        assert feats.shape == (40, window_ms // 10 + 1)
        assert model(feats[None, None]).shape == (1, 1)


def test_model_is_small():
    assert sum(p.numel() for p in build_model().parameters()) < 200_000


def test_simulated_clip_has_noise_bed_and_is_repeatable():
    speech = (0.3 * np.sin(np.arange(2400) * 0.3)).astype(np.float32)
    bank = augment.NoiseBank()
    first = augment.simulate(speech, bank, augment.clip_rng("c1", 0))
    again = augment.simulate(speech, bank, augment.clip_rng("c1", 0))
    audio, onset, snr_db = first
    np.testing.assert_array_equal(audio, again[0])
    assert 0 <= snr_db <= 20 and np.abs(audio).max() <= 1.0
    assert audio.size >= onset + 9600  # at least 1.2 s after the onset
    tail = audio[onset + speech.size : onset + 8000]
    assert np.mean(tail == 0) < 0.01
