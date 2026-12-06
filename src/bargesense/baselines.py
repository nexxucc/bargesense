"""Rule baselines: Silero VAD (with an optional minimum duration) and an energy threshold."""

from __future__ import annotations

import time

import numpy as np

from bargesense.infer import SAMPLE_RATE, normalise_audio, speech_segments

ENERGY_FRAME = SAMPLE_RATE * 32 // 1000
VAD_FRAME_MS = 32


def vad_segments(audio_8k: np.ndarray) -> list[dict]:
    """Silero segments with the baseline settings: threshold 0.5, no minimum, no padding."""
    import torch
    from silero_vad import get_speech_timestamps

    from bargesense.infer import _vad_lock, _vad_model

    if audio_8k.size == 0:
        return []
    with _vad_lock:
        return get_speech_timestamps(
            torch.from_numpy(audio_8k),
            _vad_model(),
            sampling_rate=SAMPLE_RATE,
            threshold=0.5,
            min_speech_duration_ms=0,
            min_silence_duration_ms=100,
            speech_pad_ms=0,
        )


def longest_ms(segments: list[dict]) -> float:
    return max((1000 * (s["end"] - s["start"]) / SAMPLE_RATE for s in segments), default=0.0)


def silero_stops(segments: list[dict], min_speech_ms: int = 0) -> bool:
    """Stop if any speech segment lasts at least ``min_speech_ms``."""
    return bool(segments) and longest_ms(segments) >= min_speech_ms


def silero_decision(audio: np.ndarray, sr: int, min_speech_ms: int = 0) -> dict:
    """What a voice agent using Silero VAD alone would do with this audio."""
    t0 = time.perf_counter()
    segments = vad_segments(normalise_audio(audio, sr))
    if not segments:
        label = "no_speech"
    else:
        label = "interruption" if silero_stops(segments, min_speech_ms) else "backchannel"
    return {
        "label": label,
        "p_interrupt": float(label == "interruption"),
        "window_ms": int(min_speech_ms or VAD_FRAME_MS),
        "ms": 1000.0 * (time.perf_counter() - t0),
    }


def frame_levels(audio_8k: np.ndarray) -> np.ndarray:
    """RMS level in dBFS of consecutive 32 ms frames."""
    n = audio_8k.size // ENERGY_FRAME
    frames = audio_8k[: n * ENERGY_FRAME].reshape(n, ENERGY_FRAME).astype(np.float64)
    return 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)


def longest_run_ms(levels: np.ndarray, level_db: float) -> float:
    best = run = 0
    for active in levels > level_db:
        run = run + 1 if active else 0
        best = max(best, run)
    return best * 1000 * ENERGY_FRAME / SAMPLE_RATE


def energy_stops(audio_8k: np.ndarray, level_db: float, min_active_ms: float) -> bool:
    return longest_run_ms(frame_levels(audio_8k), level_db) >= min_active_ms


def voiced_ms_after_onset(segments: list[dict], onset: int, window_ms: int) -> float:
    """Speech time inside the first ``window_ms`` from ``onset``."""
    end = onset + SAMPLE_RATE * window_ms // 1000
    samples = sum(max(0, min(s["end"], end) - max(s["start"], onset)) for s in segments)
    return 1000 * samples / SAMPLE_RATE


def gate_onset(audio_8k: np.ndarray) -> tuple[int | None, list[dict]]:
    """Onset found by the same Silero gate the detector uses, and its segments."""
    segments = speech_segments(audio_8k)
    return (segments[0]["start"] if segments else None), segments
