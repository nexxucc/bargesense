"""BargeSense inference with onnxruntime and numpy only (no torch)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

SR = 8000
CHUNK = 256
CTX = 32
GATE_MIN_SPEECH_MS = 100


def resample(x: np.ndarray, orig: int, new: int) -> np.ndarray:
    """Windowed-sinc resampling, the same method as torchaudio's default."""
    g = math.gcd(orig, new)
    o, n = orig // g, new // g
    if o == n:
        return x
    width_f, rolloff = 6, 0.99
    base = min(o, n) * rolloff
    width = math.ceil(width_f * o / base)
    idx = np.arange(-width, width + o, dtype=np.float64)[None, :] / o
    t = np.arange(0, -n, -1, dtype=np.float64)[:, None] / n + idx
    t = np.clip(t * base, -width_f, width_f)
    window = np.cos(t * math.pi / width_f / 2) ** 2
    t = t * math.pi
    with np.errstate(invalid="ignore", divide="ignore"):
        kern = np.where(t == 0, 1.0, np.sin(t) / t) * window * (base / o)
    kern = kern.astype(np.float32)
    length = x.size
    padded = np.pad(x, (width, width + o))
    steps = (padded.size - kern.shape[1]) // o + 1
    win = np.lib.stride_tricks.as_strided(
        padded, shape=(steps, kern.shape[1]), strides=(padded.strides[0] * o, padded.strides[0])
    )
    out = (win @ kern.T).reshape(-1)
    return np.ascontiguousarray(out[: math.ceil(n * length / o)], dtype=np.float32)


def normalise(audio: np.ndarray, sr: int) -> np.ndarray:
    """Mono float32 at 8 kHz with peak <= 1 (same rules as bargesense.infer)."""
    x = np.asarray(audio)
    if x.dtype.kind == "i":
        x = x.astype(np.float32) / -float(np.iinfo(x.dtype).min)
    elif x.dtype.kind == "u":
        half = (np.iinfo(x.dtype).max + 1) / 2
        x = (x.astype(np.float32) - half) / half
    else:
        x = x.astype(np.float32)
    if x.ndim == 2:
        x = x.mean(axis=0 if x.shape[0] < x.shape[1] else 1)
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
    if x.size and sr != SR:
        x = resample(x, sr, SR)
    peak = float(np.abs(x).max()) if x.size else 0.0
    if peak > 1.0:
        x = x / peak
    return np.ascontiguousarray(x, dtype=np.float32)


def segments(probs, n, min_speech_ms, min_silence_ms, pad_ms, threshold=0.5):
    """Port of silero_vad.get_speech_timestamps_from_probs at 8 kHz."""
    min_speech, min_sil, pad = SR * min_speech_ms / 1000, SR * min_silence_ms / 1000, SR * pad_ms / 1000
    neg = max(threshold - 0.15, 0.01)
    out: list[dict] = []
    cur = None
    temp_end = 0
    for i, p in enumerate(probs):
        at = CHUNK * i
        if p >= threshold and temp_end:
            temp_end = 0
        if p >= threshold and cur is None:
            cur = {"start": at}
            continue
        if p < neg and cur is not None:
            if not temp_end:
                temp_end = at
            if at - temp_end < min_sil:
                continue
            cur["end"] = temp_end
            if cur["end"] - cur["start"] > min_speech:
                out.append(cur)
            cur, temp_end = None, 0
    if cur is not None and n - cur["start"] > min_speech:
        cur["end"] = n
        out.append(cur)
    for i, s in enumerate(out):
        if i == 0:
            s["start"] = max(0, int(s["start"] - pad))
        if i != len(out) - 1:
            gap = out[i + 1]["start"] - s["end"]
            if gap < 2 * pad:
                s["end"] += gap // 2
                out[i + 1]["start"] = max(0, out[i + 1]["start"] - gap // 2)
            else:
                s["end"] = min(n, int(s["end"] + pad))
                out[i + 1]["start"] = max(0, int(out[i + 1]["start"] - pad))
        else:
            s["end"] = min(n, int(s["end"] + pad))
    return out


def padding(x, segs, length):
    if length <= 0:
        return np.zeros(0, dtype=np.float32)
    keep = np.ones(x.size, dtype=bool)
    for s in segs:
        keep[s["start"] : s["end"]] = False
    noise = x[keep]
    if noise.size < SR // 50:
        return np.zeros(length, dtype=np.float32)
    return np.resize(noise, length)


class Engine:
    def __init__(self, model_dir: str | Path):
        d = Path(model_dir)
        meta = json.loads((d / "meta.json").read_text())
        self.threshold = float(meta["threshold"])
        self.window_ms = int(meta["window_ms"])
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.vad = ort.InferenceSession(str(d / "silero_vad.onnx"), opts, providers=["CPUExecutionProvider"])
        self.cnn = ort.InferenceSession(str(d / "bargesense.onnx"), opts, providers=["CPUExecutionProvider"])

    def probs(self, x: np.ndarray) -> list[float]:
        state = np.zeros((2, 1, 128), dtype=np.float32)
        sr = np.array(SR, dtype=np.int64)
        ctx = np.zeros(CTX, dtype=np.float32)
        out = []
        for s in range(0, x.size, CHUNK):
            inp = np.zeros(CTX + CHUNK, dtype=np.float32)
            inp[:CTX] = ctx
            part = x[s : s + CHUNK]
            inp[CTX : CTX + part.size] = part
            r, state = self.vad.run(None, {"input": inp[None], "state": state, "sr": sr})
            out.append(float(r.reshape(-1)[0]))
            ctx = inp[-CTX:].copy()
        return out

    def analyse(self, audio: np.ndarray, sr: int, min_speech_ms: int = 500) -> dict:
        """Three decisions: Silero alone, Silero + minimum duration, BargeSense."""
        x = normalise(audio, sr)
        t0 = time.perf_counter()
        probs = self.probs(x)
        base = segments(probs, x.size, 0, 100, 0)
        vad_ms = 1000 * (time.perf_counter() - t0)
        longest = max((1000 * (s["end"] - s["start"]) / SR for s in base), default=0.0)

        def vad_row(min_ms):
            label = "no_speech" if not base else "interruption" if longest >= min_ms else "backchannel"
            return {"label": label, "p_interrupt": float(label == "interruption"),
                    "window_ms": int(min_ms or 32), "ms": vad_ms}

        gate = segments(probs, x.size, GATE_MIN_SPEECH_MS, 100, 30)
        t1 = time.perf_counter()
        if not gate:
            ours = {"label": "no_speech", "p_interrupt": 0.0}
        else:
            n = SR * self.window_ms // 1000
            start = gate[0]["start"]
            w = x[start : start + n]
            w = np.concatenate([w, padding(x, gate, n - w.size)]).astype(np.float32)
            p = float(self.cnn.run(None, {"wave": w[None]})[0].reshape(-1)[0])
            ours = {"label": "interruption" if p >= self.threshold else "backchannel", "p_interrupt": p}
        ours.update(window_ms=self.window_ms, ms=1000 * (time.perf_counter() - t1))
        return {"bargesense": ours, "silero": vad_row(0), "silero_min": vad_row(min_speech_ms)}
