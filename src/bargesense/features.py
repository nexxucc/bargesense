"""Log-mel features, shared by training, evaluation and the demo."""

from __future__ import annotations

from functools import lru_cache

import torch
import torchaudio

DEFAULTS = {
    "sample_rate": 8000,
    "n_fft": 256,
    "win_length": 200,  # 25 ms
    "hop_length": 80,  # 10 ms
    "n_mels": 40,
    "f_min": 50.0,
    "f_max": 4000.0,
}


@lru_cache(maxsize=4)
def _mel_transform(params: tuple) -> torchaudio.transforms.MelSpectrogram:
    return torchaudio.transforms.MelSpectrogram(**dict(params))


def log_mel(wave: torch.Tensor, config: dict | None = None) -> torch.Tensor:
    """``[samples]`` (or ``[batch, samples]``) at 8 kHz -> ``[..., n_mels, frames]``.

    ``config["mean"]`` and ``config["std"]`` (per mel band, from the training set) are applied
    when present. Nothing is computed from the clip as a whole, so a decision never depends on
    audio outside the window.
    """
    config = config or {}
    params = tuple((k, config.get(k, v)) for k, v in DEFAULTS.items())
    feats = torch.log(_mel_transform(params)(wave) + 1e-6)
    if "mean" in config:
        mean = torch.as_tensor(config["mean"], dtype=feats.dtype)
        std = torch.as_tensor(config["std"], dtype=feats.dtype)
        feats = (feats - mean[:, None]) / std[:, None]
    return feats
