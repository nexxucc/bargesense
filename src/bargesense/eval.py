"""Tune every system on validation, then score the test set and the noise-only set once.

Run: ``python -m bargesense.eval --config configs/train.yaml``

Writes per-system rows, per-clip predictions, threshold curves and a summary with bootstrap
intervals to the results directory, and exports the demo checkpoint.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from bargesense import baselines, dataset, metrics, scoring
from bargesense.data import augment
from bargesense.infer import Detector
from bargesense.model import build_model
from bargesense.train import run_path

SR = augment.SAMPLE_RATE
FIXED_MINDUR_MS = (200, 250, 500)
MINDUR_GRID = range(100, 1001, 50)
ENERGY_LEVELS = range(-60, -8, 2)
ENERGY_DURATIONS = range(32, 1001, 32)
NOISE_CLIPS, NOISE_SECONDS = 500, 3
HEADLINE_TOLERANCE = 0.02


@dataclass
class Prepared:
    """One evaluation set with everything that does not depend on a system's setting."""

    audio: list
    gold: np.ndarray
    gated: list
    vad_longest: np.ndarray
    levels: list
    runs: dict = field(default_factory=dict)  # level -> longest active run per clip

    @classmethod
    def build(cls, audio: list, gold: np.ndarray) -> Prepared:
        gated = scoring.gate_all(audio)
        longest = np.array([baselines.longest_ms(baselines.vad_segments(g[0])) for g in gated])
        return cls(audio, gold, gated, longest, [baselines.frame_levels(g[0]) for g in gated])

    def mindur(self, min_ms: int) -> np.ndarray:
        return (self.vad_longest > 0) & (self.vad_longest >= min_ms)

    def energy(self, level_db: int, min_ms: int) -> np.ndarray:
        if level_db not in self.runs:
            self.runs[level_db] = np.array(
                [baselines.longest_run_ms(x, level_db) for x in self.levels]
            )
        return self.runs[level_db] >= min_ms

    def voiced(self, window_ms: int) -> np.ndarray:
        """Voiced milliseconds in the first window after the gate onset; -1 without speech."""
        return np.array(
            [
                -1.0 if onset is None else baselines.voiced_ms_after_onset(seg, onset, window_ms)
                for _, onset, seg in self.gated
            ]
        )


def model_stops(score: np.ndarray, threshold: float) -> np.ndarray:
    """A clip without speech has a NaN score and never stops the agent."""
    return np.nan_to_num(score, nan=-1.0) >= threshold


def load_run(path: Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


def calibrate(gold: np.ndarray, score: np.ndarray) -> tuple[float, bool]:
    found = score[np.isfinite(score)]
    decisions = {float(t): model_stops(score, t) for t in metrics.threshold_candidates(found)}
    return metrics.pick_setting(gold, decisions)


def noise_set(noise_dir: Path) -> list:
    bank = augment.NoiseBank.from_dir(noise_dir, "test")
    rng = np.random.default_rng(dataset.EVAL_SEED)
    out = []
    for _ in range(NOISE_CLIPS):
        x = bank.sample(SR * NOISE_SECONDS, rng) * 10 ** (rng.uniform(-10, 10) / 20)
        out.append((x / max(1.0, float(np.abs(x).max()))).astype(np.float32))
    return out


def compute_ms(decide, audio: list) -> tuple[float, float]:
    """Median and 95th percentile of single-clip decision time."""
    times = []
    for clip in audio:
        t0 = time.perf_counter()
        decide(clip)
        times.append(1000 * (time.perf_counter() - t0))
    return float(np.median(times)), float(np.percentile(times, 95))


def subsets(table: pd.DataFrame) -> dict:
    out = {"sim_test": np.ones(len(table), dtype=bool)}
    for src in sorted(table.src.unique()):
        out[f"sim_test:{src}"] = (table.src == src).to_numpy()
    if "lang" in table:
        for lang in ("hindi", "hinglish"):
            out[f"sim_test_{lang}"] = (table.lang == lang).to_numpy()
    out["sim_test:no_proxy"] = (table.source_rule != "proxy_onset").to_numpy()
    return out


def row_for(experiment, name, window_ms, gold, stops, latency, test_set, notes) -> dict:
    """Average the rates over training seeds (``stops`` has one decision array per seed)."""
    each = [metrics.rates(gold, s) for s in stops]

    def mean(key):
        value = float(np.mean([r[key] for r in each]))
        return "NA" if np.isnan(value) else round(value, 4)

    notes = [f"n_bc={each[0]['n_backchannel']}", f"n_int={each[0]['n_interruption']}", *notes]
    if len(each) > 1:
        notes += [
            f"std_fsr={np.std([r['false_stop'] for r in each]):.4f}",
            f"std_mir={np.std([r['missed_interrupt'] for r in each]):.4f}",
        ]
    return {
        "experiment": experiment,
        "system": name,
        "window_ms": window_ms,
        "false_stop": mean("false_stop"),
        "missed_interrupt": mean("missed_interrupt"),
        "f1": mean("f1"),
        "latency_ms": round(latency, 1),
        "test_set": test_set,
        "notes": "; ".join(notes),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--experiment", default="main")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    torch.set_num_threads(1)
    out_dir = Path(cfg["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(cfg["manifest"])
    noise_dir = Path(cfg["noise_dir"])
    sims = {s: dataset.simulated_set(table, s, noise_dir) for s in ("val", "test")}
    val, test = (
        Prepared.build(sims[s].audio, (sims[s].table.label == "interruption").to_numpy())
        for s in ("val", "test")
    )
    noise = noise_set(noise_dir)
    noise = Prepared.build(noise, np.zeros(len(noise), dtype=bool))
    windows = [
        n for n in cfg["windows_ms"] if all(run_path(cfg, n, s).exists() for s in cfg["seeds"])
    ]
    if not windows:
        raise SystemExit("no trained runs found; run bargesense.train first")

    # systems: name -> (window_ms, test decisions per seed, noise decisions per seed, setting)
    systems, val_mir, runs, curves = {}, {}, {}, []
    for n in windows:
        test_stops, noise_stops, thetas, mirs = [], [], [], []
        for seed in cfg["seeds"]:
            model, ckpt = load_run(run_path(cfg, n, seed))
            by_set = {
                name: scoring.scores(model, ckpt["config"], part.gated, n)
                for name, part in (("val", val), ("test", test), ("noise", noise))
            }
            theta, within = calibrate(val.gold, by_set["val"])
            ckpt["threshold"] = theta
            torch.save(ckpt, run_path(cfg, n, seed))
            mirs.append(
                metrics.rates(val.gold, model_stops(by_set["val"], theta))["missed_interrupt"]
            )
            test_stops.append(model_stops(by_set["test"], theta))
            noise_stops.append(model_stops(by_set["noise"], theta))
            thetas.append(f"{theta:.3f}{'' if within else '(over budget)'}")
            runs[(n, seed)] = (mirs[-1], theta, by_set["test"])
            for split, gold in (("val", val.gold), ("test", test.gold)):
                for t in np.linspace(0.02, 0.98, 49):
                    r = metrics.rates(gold, model_stops(by_set[split], t))
                    curves.append({"window_ms": n, "seed": seed, "split": split, "theta": t, **r})
        val_mir[n] = float(np.mean(mirs))
        setting = "theta=" + "|".join(thetas)
        systems[("bargesense", n)] = (n, test_stops, noise_stops, setting)

        voiced = {d: val.voiced(n) >= d for d in range(32, n + 1, 16)}
        d, _ = metrics.pick_setting(val.gold, voiced)
        systems[("duration_only", n)] = (
            n,
            [test.voiced(n) >= d],
            [noise.voiced(n) >= d],
            f"D={d}",
        )

    headline = min(n for n in windows if val_mir[n] <= min(val_mir.values()) + HEADLINE_TOLERANCE)

    systems[("silero", 32)] = (32, [test.mindur(0)], [noise.mindur(0)], "min_speech=0")
    tuned_t, _ = metrics.pick_setting(val.gold, {t: val.mindur(t) for t in MINDUR_GRID})
    for t in sorted({*FIXED_MINDUR_MS, tuned_t}):
        name = "silero_mindur_tuned" if t == tuned_t else "silero_mindur"
        systems[(name, t)] = (t, [test.mindur(t)], [noise.mindur(t)], f"T={t}")
    grid = {(lv, d): val.energy(lv, d) for lv in ENERGY_LEVELS for d in ENERGY_DURATIONS}
    (level, duration), _ = metrics.pick_setting(val.gold, grid)
    systems[("energy", duration)] = (
        duration,
        [test.energy(level, duration)],
        [noise.energy(level, duration)],
        f"L={level}dB D={duration}",
    )

    # compute time, single thread, measured on test clips
    cnn_ms = {}
    for n in windows:
        detector = Detector(str(run_path(cfg, n, cfg["seeds"][0])))
        cnn_ms[n] = compute_ms(lambda x, d=detector, w=n: d.predict(x, SR, window_ms=w), test.audio)
    silero_ms = compute_ms(lambda x: baselines.silero_decision(x, SR), test.audio)
    energy_ms = compute_ms(lambda x: baselines.energy_stops(x, level, duration), test.audio)
    gate_ms = compute_ms(baselines.gate_onset, test.audio)
    per_system = {"energy": energy_ms, "duration_only": gate_ms}

    rows, preds = [], []
    part_masks = subsets(sims["test"].table)
    groups = sims["test"].table.speaker.to_numpy()
    summary = {"headline_window_ms": headline, "val_mir_by_window": val_mir, "systems": {}}
    for (name, key), (window_ms, stops, noise_stops, setting) in systems.items():
        compute = cnn_ms[key] if name == "bargesense" else per_system.get(name, silero_ms)
        latency = window_ms + compute[0]
        noise_rate = float(np.mean([s.mean() for s in noise_stops]))
        for test_set, keep in part_masks.items():
            notes = [setting, f"p95_ms={compute[1]:.1f}", f"noise_fsr={noise_rate:.4f}"]
            if test_set == "sim_test":
                ci = metrics.bootstrap_ci(test.gold, stops, groups)
                for metric, label in (
                    ("false_stop", "ci_fsr"),
                    ("missed_interrupt", "ci_mir"),
                    ("f1", "ci_f1"),
                ):
                    notes.append(f"{label}={ci[metric][0]:.3f}-{ci[metric][1]:.3f}")
                summary["systems"][f"{name}@{window_ms}"] = {"setting": setting, "ci": ci}
            rows.append(
                row_for(
                    args.experiment,
                    name,
                    window_ms,
                    test.gold[keep],
                    [s[keep] for s in stops],
                    latency,
                    test_set,
                    notes,
                )
            )
        rows.append(
            {
                "experiment": args.experiment,
                "system": name,
                "window_ms": window_ms,
                "false_stop": round(noise_rate, 4),
                "missed_interrupt": "NA",
                "f1": "NA",
                "latency_ms": round(latency, 1),
                "test_set": "noise_only",
                "notes": f"n={NOISE_CLIPS}; {setting}",
            }
        )
        for i, stop in enumerate(stops):
            seed = cfg["seeds"][i] if name == "bargesense" else ""
            frame = sims["test"].table[["clip_id", "label", "source_rule", "word"]].copy()
            frame = frame.rename(columns={"word": "keyword"})
            frame["source"] = sims["test"].table.src
            frame["speaker"] = groups
            frame["snr_db"] = np.round(sims["test"].snr_db, 2)
            frame["system"], frame["window_ms"], frame["seed"] = name, window_ms, seed
            frame["p_interrupt"] = runs[(window_ms, seed)][2] if name == "bargesense" else np.nan
            frame["pred"] = np.where(stop, "interruption", "backchannel")
            preds.append(frame)

    # paired differences: the headline CNN against the best rule on validation and duration only
    rules = {k: v for k, v in systems.items() if k[0] not in ("bargesense", "duration_only")}
    val_rules = {}
    for name, key in rules:
        if name == "energy":
            val_rules[(name, key)] = val.energy(level, duration)
        else:
            val_rules[(name, key)] = val.mindur(0 if name == "silero" else key)
    best_rule, _ = metrics.pick_setting(val.gold, val_rules)
    cnn = systems[("bargesense", headline)][1]
    summary["best_rule"] = f"{best_rule[0]}@{best_rule[1]}"
    pairs = (("vs_best_rule", best_rule), ("vs_duration_only", ("duration_only", headline)))
    for label, other in pairs:
        summary[label] = metrics.bootstrap_ci(test.gold, cnn, groups, other=systems[other][1])

    seed = min(cfg["seeds"], key=lambda s: runs[(headline, s)][0])
    _, ckpt = load_run(run_path(cfg, headline, seed))
    torch.save(ckpt, cfg["artifact"])
    summary["artifact"] = {"window_ms": headline, "seed": seed, "threshold": ckpt["threshold"]}

    pd.DataFrame(rows).to_csv(out_dir / "rows.csv", index=False)
    pd.concat(preds).to_csv(out_dir / "preds_test.csv", index=False)
    pd.DataFrame(curves).to_csv(out_dir / "threshold_curves.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    shown = pd.DataFrame(rows).query("test_set == 'sim_test'")
    print(shown.drop(columns=["notes", "experiment", "test_set"]).to_string(index=False))
    print(f"headline window {headline} ms; best rule {summary['best_rule']}")


if __name__ == "__main__":
    main()
