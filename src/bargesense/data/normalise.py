"""Convert every raw recording to 16 kHz mono PCM16 under ``data/interim/16k/<set>/``.

Run: ``python -m bargesense.data.normalise``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from bargesense.data.download import RAW_DIR

OUT_DIR = Path("data/interim/16k")
TARGET_SR = 16000
AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3"}


def to_mono_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """Mix ``(frames,)`` or ``(frames, channels)`` float audio to mono at 16 kHz."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != TARGET_SR and x.size:
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, TARGET_SR).numpy()
    return np.clip(x, -1.0, 1.0)


def output_path(src: Path, raw_dir: Path, out_dir: Path) -> Path:
    return (out_dir / src.relative_to(raw_dir)).with_suffix(".wav")


def convert_tree(raw_dir: Path = RAW_DIR, out_dir: Path = OUT_DIR) -> tuple[int, list[Path]]:
    """Convert all audio below ``raw_dir``; return (files written, unreadable files)."""
    written, failed = 0, []
    for src in sorted(raw_dir.rglob("*")):
        if src.suffix.lower() not in AUDIO_SUFFIXES:
            continue
        dst = output_path(src, raw_dir, out_dir)
        if dst.exists():
            continue
        try:
            audio, sr = sf.read(src, dtype="float32")
        except sf.LibsndfileError:
            failed.append(src)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(dst, to_mono_16k(audio, sr), TARGET_SR, subtype="PCM_16")
        written += 1
    return written, failed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    written, failed = convert_tree(args.raw_dir, args.out_dir)
    print(f"written: {written}  unreadable: {len(failed)}")
    for path in failed[:10]:
        print(f"  unreadable: {path}")


if __name__ == "__main__":
    main()
