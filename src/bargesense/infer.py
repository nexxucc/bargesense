"""Inference: backchannel vs interruption decision for one stretch of caller audio."""

from __future__ import annotations

import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torchaudio

SAMPLE_RATE = 8000
DEFAULT_WINDOW_MS = 500
# Lowest speech duration the gate accepts; short backchannels ("hmm") must get through.
GATE_MIN_SPEECH_MS = 100
STUB_THRESHOLD = 0.5
STUB_SATURATION_MS = 1000.0

# The Silero model keeps internal state, so calls must not interleave.
_vad_lock = threading.Lock()


def normalise_audio(audio: np.ndarray, sr: int) -> np.ndarray:
    """Return float32 mono audio at 8 kHz with peak <= 1.

    Accepts int or float input, mono or 2-D with channels on either axis. Quiet audio is not
    amplified.
    """
    if sr <= 0:
        raise ValueError(f"sample rate must be positive, got {sr}")
    x = np.asarray(audio)
    if x.dtype.kind == "u":
        half = (np.iinfo(x.dtype).max + 1) / 2
        x = (x.astype(np.float32) - half) / half
    elif x.dtype.kind == "i":
        x = x.astype(np.float32) / -float(np.iinfo(x.dtype).min)
    elif x.dtype.kind == "f":
        x = x.astype(np.float32)
    else:
        raise ValueError(f"unsupported audio dtype {x.dtype}")
    if x.ndim == 2:
        x = x.mean(axis=0 if x.shape[0] < x.shape[1] else 1)
    if x.ndim != 1:
        raise ValueError(f"audio must be 1-D or 2-D, got shape {np.shape(audio)}")
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
    if x.size and sr != SAMPLE_RATE:
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SAMPLE_RATE).numpy()
    peak = float(np.abs(x).max()) if x.size else 0.0
    if peak > 1.0:
        x = x / peak
    return np.ascontiguousarray(x, dtype=np.float32)


@lru_cache(maxsize=1)
def _vad_model():
    from silero_vad import load_silero_vad

    return load_silero_vad()


def speech_segments(
    audio_8k: np.ndarray, min_speech_ms: int = GATE_MIN_SPEECH_MS, speech_pad_ms: int = 30
) -> list[dict]:
    """Silero VAD speech segments as sample offsets: [{"start": int, "end": int}, ...]."""
    from silero_vad import get_speech_timestamps

    if audio_8k.size == 0:
        return []
    with _vad_lock:
        return get_speech_timestamps(
            torch.from_numpy(audio_8k),
            _vad_model(),
            sampling_rate=SAMPLE_RATE,
            min_speech_duration_ms=min_speech_ms,
            speech_pad_ms=speech_pad_ms,
        )


def _padding(x: np.ndarray, segments: list[dict], length: int) -> np.ndarray:
    """Fill for a short window: the clip's own non-speech background, else silence.

    A phone line keeps carrying background noise after the caller stops, so exact zeros would
    be unlike what the model hears on a call.
    """
    if length <= 0:
        return np.zeros(0, dtype=np.float32)
    background = np.ones(x.size, dtype=bool)
    for segment in segments:
        background[segment["start"] : segment["end"]] = False
    noise = x[background]
    if noise.size < SAMPLE_RATE // 50:  # under 20 ms is too little to repeat
        return np.zeros(length, dtype=np.float32)
    return np.resize(noise, length)


class Detector:
    """Decide whether caller speech is a backchannel or an interruption.

    With ``model_path=None`` a deterministic placeholder scores speech by its duration only.
    It exists so the demo can run without a trained checkpoint.
    """

    def __init__(self, model_path: str | None = None):
        self.is_stub = model_path is None
        self.threshold = STUB_THRESHOLD
        self.window_ms = DEFAULT_WINDOW_MS
        self._model = None
        self._config: dict = {}
        if model_path is not None:
            self._load(Path(model_path))

    def _load(self, path: Path) -> None:
        from bargesense.model import build_model

        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self._config = ckpt["config"]
        self.threshold = float(ckpt["threshold"])
        self.window_ms = int(ckpt["window_ms"])
        self._model = build_model(self._config)
        self._model.load_state_dict(ckpt["state_dict"])
        self._model.eval()

    def _score(self, window: np.ndarray, speech_samples: int) -> float:
        if self._model is None:
            speech_ms = 1000.0 * speech_samples / SAMPLE_RATE
            return min(speech_ms / STUB_SATURATION_MS, 1.0)

        from bargesense.features import log_mel

        with torch.inference_mode():
            feats = log_mel(torch.from_numpy(window), self._config)
            logit = self._model(feats[None, None])
        return float(torch.sigmoid(logit).reshape(-1)[0])

    def predict(self, audio: np.ndarray, sr: int, window_ms: int = DEFAULT_WINDOW_MS) -> dict:
        """Score the first ``window_ms`` of audio from the onset of detected speech."""
        if window_ms <= 0:
            raise ValueError(f"window_ms must be positive, got {window_ms}")
        t0 = time.perf_counter()
        x = normalise_audio(audio, sr)
        segments = speech_segments(x)
        if not segments:
            label, p = "no_speech", 0.0
        else:
            n = SAMPLE_RATE * window_ms // 1000
            start, end = segments[0]["start"], segments[0]["end"]
            window = x[start : start + n]
            window = np.concatenate([window, _padding(x, segments, n - window.size)])
            p = self._score(window, end - start)
            label = "interruption" if p >= self.threshold else "backchannel"
        return {
            "label": label,
            "p_interrupt": float(p),
            "window_ms": int(window_ms),
            "ms": 1000.0 * (time.perf_counter() - t0),
        }
