"""Batched model scores that reproduce ``Detector.predict`` clip by clip."""

from __future__ import annotations

import numpy as np
import torch

from bargesense.baselines import gate_onset
from bargesense.features import log_mel
from bargesense.infer import SAMPLE_RATE, _padding, normalise_audio


def gate_all(audio: list[np.ndarray]) -> list[tuple]:
    """``(normalised audio, onset or None, segments)`` per clip."""
    out = []
    for clip in audio:
        x = normalise_audio(clip, SAMPLE_RATE)
        onset, segments = gate_onset(x)
        out.append((x, onset, segments))
    return out


def window_at(x: np.ndarray, onset: int, segments: list[dict], window_ms: int) -> np.ndarray:
    n = SAMPLE_RATE * window_ms // 1000
    window = x[onset : onset + n]
    return np.concatenate([window, _padding(x, segments, n - window.size)])


@torch.inference_mode()
def scores(model, config: dict, gated: list[tuple], window_ms: int) -> np.ndarray:
    """P(interrupt) per clip; NaN where the gate found no speech (the agent keeps talking)."""
    out = np.full(len(gated), np.nan)
    found = [i for i, (_, onset, _) in enumerate(gated) if onset is not None]
    model.eval()
    for lo in range(0, len(found), 256):
        index = found[lo : lo + 256]
        windows = np.stack([window_at(*gated[i], window_ms) for i in index])
        feats = log_mel(torch.from_numpy(windows), config)
        out[index] = torch.sigmoid(model(feats[:, None])).reshape(-1).numpy()
    return out
