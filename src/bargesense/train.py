"""Train one CNN per decision window and seed; early stopping on validation loss.

Run: ``python -m bargesense.train --config configs/train.yaml``
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from bargesense import dataset
from bargesense.data import augment
from bargesense.features import DEFAULTS, log_mel
from bargesense.model import build_model

SR = augment.SAMPLE_RATE


def cut_window(audio: np.ndarray, start: int, n: int) -> np.ndarray:
    """``n`` samples from ``start``; the simulated bed is always long enough."""
    start = min(max(start, 0), audio.size - n)
    return audio[start : start + n]


def augmented_windows(
    clips: list, bank, rng: np.random.Generator, window_ms: int, cfg: dict
) -> np.ndarray:
    n = SR * window_ms // 1000
    out = np.empty((len(clips), n), dtype=np.float32)
    low, high = cfg["jitter_ms"]
    for i, speech in enumerate(clips):
        mix, onset, _ = augment.simulate(
            speech,
            bank,
            rng,
            min_after_onset_ms=max(1200, window_ms + high),
            snr_range=tuple(cfg["snr_db"]),
            gain_db=cfg["gain_db"],
        )
        jitter = int(rng.integers(low, high + 1)) * SR // 1000
        out[i] = cut_window(mix, onset + jitter, n)
    return out


def fixed_windows(sim: dataset.Simulated, window_ms: int) -> np.ndarray:
    n = SR * window_ms // 1000
    return np.stack([cut_window(a, o, n) for a, o in zip(sim.audio, sim.onset, strict=True)])


def mask(feats: torch.Tensor, cfg: dict, rng: np.random.Generator) -> torch.Tensor:
    """SpecAugment-style frequency and time masks on normalised features (mean 0)."""
    batch, mels, frames = feats.shape
    for i in range(batch):
        for axis, size, (count, widest) in (
            (0, mels, cfg["freq_masks"]),
            (1, frames, cfg["time_masks"]),
        ):
            widest = min(widest, size // 8)
            for _ in range(count):
                width = int(rng.integers(widest + 1))
                start = int(rng.integers(size - width + 1))
                if axis == 0:
                    feats[i, start : start + width, :] = 0
                else:
                    feats[i, :, start : start + width] = 0
    return feats


def band_statistics(windows: np.ndarray) -> tuple[list, list]:
    feats = log_mel(torch.from_numpy(windows))
    return feats.mean(dim=(0, 2)).tolist(), feats.std(dim=(0, 2)).clamp_min(1e-3).tolist()


def train_one(data: dict, window_ms: int, seed: int, cfg: dict) -> dict:
    """Return a checkpoint (without a decision threshold) for one window and seed."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    labels = torch.from_numpy(data["train_y"])
    first = augmented_windows(data["train"], data["bank"], rng, window_ms, cfg)
    mean, std = band_statistics(first)
    config = {
        **DEFAULTS,
        "channels": cfg["channels"],
        "dropout": cfg["dropout"],
        "mean": mean,
        "std": std,
    }
    val_x = log_mel(torch.from_numpy(fixed_windows(data["val"], window_ms)), config)[:, None]
    val_y = torch.from_numpy(data["val_y"])
    positives = float(labels.sum())
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor((len(labels) - positives) / max(positives, 1.0))
    )
    val_positives = float(val_y.sum())
    val_loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor((len(val_y) - val_positives) / max(val_positives, 1.0))
    )
    model = build_model(config)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    best_loss, best_state, since_best, best_epoch = float("inf"), None, 0, 0
    for epoch in range(cfg["max_epochs"]):
        windows = augmented_windows(data["train"], data["bank"], rng, window_ms, cfg)
        feats = log_mel(torch.from_numpy(windows), config)
        feats = mask(feats, cfg, rng)[:, None]
        model.train()
        order = torch.from_numpy(rng.permutation(len(labels)))
        for index in order.split(cfg["batch_size"]):
            if len(index) < 2:
                continue
            optimiser.zero_grad()
            loss_fn(model(feats[index]).reshape(-1), labels[index]).backward()
            optimiser.step()
        model.eval()
        with torch.inference_mode():
            val_loss = float(val_loss_fn(model(val_x).reshape(-1), val_y))
        if val_loss < best_loss - 1e-4:
            best_loss, best_state, since_best = val_loss, copy.deepcopy(model.state_dict()), 0
            best_epoch = epoch
        else:
            since_best += 1
            if since_best >= cfg["patience"]:
                break
    print(f"window {window_ms} seed {seed}: val loss {best_loss:.4f} at epoch {best_epoch + 1}")
    return {"state_dict": best_state, "config": config, "threshold": 0.5, "window_ms": window_ms}


def load_data(cfg: dict) -> dict:
    table = pd.read_csv(cfg["manifest"])
    train = table[table.split == "train"].reset_index(drop=True)
    val = dataset.simulated_set(table, "val", Path(cfg["noise_dir"]))
    return {
        "train": dataset.load_clips(train),
        "train_y": (train.label == "interruption").to_numpy(np.float32),
        "bank": augment.NoiseBank.from_dir(cfg["noise_dir"], "train"),
        "val": val,
        "val_y": (val.table.label == "interruption").to_numpy(np.float32),
    }


def run_path(cfg: dict, window_ms: int, seed: int) -> Path:
    return Path(cfg["runs_dir"]) / f"n{window_ms}_s{seed}.pt"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--windows", type=int, nargs="*")
    parser.add_argument("--seeds", type=int, nargs="*")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    data = load_data(cfg)
    print(f"train {len(data['train'])} clips, val {len(data['val'].audio)} clips")
    Path(cfg["runs_dir"]).mkdir(parents=True, exist_ok=True)
    for window_ms in args.windows or cfg["windows_ms"]:
        for seed in args.seeds or cfg["seeds"]:
            torch.save(train_one(data, window_ms, seed, cfg), run_path(cfg, window_ms, seed))


if __name__ == "__main__":
    main()
