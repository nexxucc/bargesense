"""Clip loading and the fixed telephony copies used for validation and test."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from bargesense.data import augment

NOISE_DIR = Path("data/noise")
EVAL_SEED = 1000


def load_clips(table: pd.DataFrame) -> list[np.ndarray]:
    """The speech of every manifest row at 8 kHz."""
    clips = []
    for row in table.itertuples():
        info = sf.info(row.audio)
        audio, sr = sf.read(
            row.audio,
            start=int(row.start * info.samplerate),
            stop=int(row.end * info.samplerate),
            dtype="float32",
        )
        clips.append(augment.to_8k(audio, sr))
    return clips


@dataclass
class Simulated:
    table: pd.DataFrame
    audio: list
    onset: list  # true onset in samples
    snr_db: list


def simulated_set(table: pd.DataFrame, split: str, noise_dir: Path = NOISE_DIR) -> Simulated:
    """Telephony copies of one split, identical on every call, with that split's noise."""
    part = table[table.split == split].reset_index(drop=True)
    bank = augment.NoiseBank.from_dir(noise_dir, split)
    audio, onsets, snrs = [], [], []
    for clip_id, speech in zip(part.clip_id, load_clips(part), strict=True):
        mix, onset, snr = augment.simulate(speech, bank, augment.clip_rng(clip_id, EVAL_SEED))
        audio.append(mix)
        onsets.append(onset)
        snrs.append(snr)
    return Simulated(part, audio, onsets, snrs)
