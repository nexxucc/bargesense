"""Telephony simulation: 8 kHz, noise at a chosen SNR, random gain."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

SAMPLE_RATE = 8000
FADE_MS = 10
SPLITS = ("train", "val", "test")


def to_8k(audio: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != SAMPLE_RATE and x.size:
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SAMPLE_RATE).numpy()
    return x


def fade(x: np.ndarray, ms: int = FADE_MS) -> np.ndarray:
    """Short linear fade in and out so cut points carry no click."""
    n = min(SAMPLE_RATE * ms // 1000, x.size // 2)
    if n == 0:
        return x
    y = x.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def noise_split(path: Path) -> str:
    """Stable split of noise files (70/15/15) by file name, so splits never share noise."""
    bucket = int(hashlib.sha1(path.name.encode()).hexdigest(), 16) % 100
    return "train" if bucket < 70 else "val" if bucket < 85 else "test"


class NoiseBank:
    """Noise segments for one split; synthetic coloured noise if no files are given."""

    def __init__(self, files: list[Path] | None = None):
        self.clips = []
        for path in sorted(files or []):
            audio, sr = sf.read(path, dtype="float32")
            x = to_8k(audio, sr)
            if x.size and np.abs(x).max() > 0:
                self.clips.append(x)

    @classmethod
    def from_dir(cls, root: Path, split: str) -> NoiseBank:
        return cls([p for p in sorted(Path(root).rglob("*.wav")) if noise_split(p) == split])

    def sample(self, length: int, rng: np.random.Generator) -> np.ndarray:
        if not self.clips:
            white = rng.standard_normal(length).astype(np.float32)
            colour = rng.uniform(0.0, 0.97)  # 0 = white, near 1 = low-frequency heavy
            out = np.empty_like(white)
            prev = 0.0
            for i, v in enumerate(white):
                prev = colour * prev + v
                out[i] = prev
            return out
        clip = self.clips[rng.integers(len(self.clips))]
        start = int(rng.integers(clip.size))
        return np.take(clip, np.arange(start, start + length), mode="wrap")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0


def simulate(
    speech: np.ndarray,
    bank: NoiseBank,
    rng: np.random.Generator,
    *,
    lead_ms: int = 300,
    min_after_onset_ms: int = 1200,
    snr_range: tuple[float, float] = (0.0, 20.0),
    gain_db: float = 10.0,
) -> tuple[np.ndarray, int, float]:
    """Lay an 8 kHz clip on a noise bed.

    Returns ``(audio, onset_sample, snr_db)``. The bed starts before the speech and runs at
    least ``min_after_onset_ms`` past the onset, so a decision window never contains digital
    silence, whatever the clip length.
    """
    onset = SAMPLE_RATE * lead_ms // 1000
    speech = fade(speech.astype(np.float32))
    length = onset + max(speech.size, SAMPLE_RATE * min_after_onset_ms // 1000) + onset
    noise = bank.sample(length, rng)
    snr_db = float(rng.uniform(*snr_range))
    speech_level, noise_level = rms(speech), rms(noise)
    if speech_level > 0 and noise_level > 0:
        noise = noise * (speech_level / noise_level / 10 ** (snr_db / 20))
    mix = noise.astype(np.float32)
    mix[onset : onset + speech.size] += speech
    mix *= 10 ** (float(rng.uniform(-gain_db, gain_db)) / 20)
    peak = float(np.abs(mix).max())
    if peak > 1.0:
        mix /= peak
    return mix.astype(np.float32), onset, snr_db


def clip_rng(clip_id: str, seed: int) -> np.random.Generator:
    """Generator fixed by clip and seed: the same simulated copy for every system."""
    digest = hashlib.sha1(f"{seed}:{clip_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))
