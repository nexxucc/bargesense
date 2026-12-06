"""Build ``data/clips/manifest.csv``: labelled clips with a speaker-disjoint split.

Run: ``python -m bargesense.data.clips``
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from bargesense.data.label import BACKCHANNEL, Lexicon, label_utterance, utterance_lang

WORDS_DIR = Path("data/interim/words")
ACC_RAW = Path("data/raw/acc-hinglish")
ACC_AUDIO = Path("data/interim/16k/acc-hinglish")
INDIC_AUDIO = Path("data/interim/indicvoices")
MANIFEST = Path("data/clips/manifest.csv")
SPLIT_SHARES = {"train": 0.70, "val": 0.15, "test": 0.15}
SPEAKER_CAP = 0.05
COLUMNS = [
    "clip_id", "src", "speaker", "audio", "start", "end", "word", "label", "source_rule",
    "score", "transcript", "lang", "split",
]  # fmt: skip


def unpack(words_dir: Path = WORDS_DIR, target: Path = INDIC_AUDIO) -> None:
    """Unpack the audio archive written by the alignment kernel."""
    archive = words_dir / "indicvoices.tar"
    if archive.exists() and not target.exists():
        with tarfile.open(archive) as tar:
            tar.extractall(target.parent, filter="data")


def acc_utterances() -> dict:
    """``relative audio path -> (speaker, transcript, audio file)`` for the Hinglish set."""
    texts = {}
    for txt in ACC_RAW.rglob("*.txt"):
        for line in txt.read_text(encoding="utf-8", errors="replace").splitlines():
            name, sep, text = line.partition(",")
            if sep and name.strip().lower().endswith(".wav"):
                texts[name.strip()] = text.strip()
    return {
        wav.relative_to(ACC_AUDIO).as_posix(): (wav.name[:4], texts[wav.name], wav)
        for wav in ACC_AUDIO.rglob("*.wav")
        if wav.name in texts
    }


def indic_utterances() -> dict:
    table = INDIC_AUDIO / "utterances.csv"
    if not table.exists():
        return {}
    with table.open(encoding="utf-8", newline="") as f:
        return {
            row["audio"]: (
                row["speaker_id"],
                (row.get("verbatim") or row.get("text") or "").strip(),
                INDIC_AUDIO / row["audio"],
            )
            for row in csv.DictReader(f)
        }


def speech_bounds(path: Path, floor_db: float = 30.0) -> tuple[float, float] | None:
    """Start and end of the part within ``floor_db`` of the loudest 20 ms frame."""
    audio, sr = sf.read(path, dtype="float32")
    frame = sr // 50
    n = audio.size // frame
    if n == 0:
        return None
    level = np.sqrt(np.mean(audio[: n * frame].reshape(n, frame) ** 2, axis=1))
    if level.max() <= 0:
        return None
    loud = np.flatnonzero(level >= level.max() * 10 ** (-floor_db / 20))
    return float(loud[0] * frame / sr), float((loud[-1] + 1) * frame / sr)


def candidates(words_file: Path, lexicon: Lexicon) -> pd.DataFrame:
    sources = {"acc-hinglish": acc_utterances(), "indicvoices": indic_utterances()}
    rows = []
    with words_file.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            known = sources.get(record["set"], {}).get(record["audio"])
            if known is None:
                continue
            speaker, text, path = known
            bounds = None
            if record["set"] == "indicvoices":
                flags = lexicon.backchannel_flags([w["word"].lower() for w in record["words"]])
                if not record["words"] or any(flags):
                    bounds = speech_bounds(path)
            for clip in label_utterance(text, record["words"], lexicon, bounds):
                stem = Path(record["audio"]).stem
                rows.append(
                    {
                        "clip_id": f"{record['set']}:{stem}:{int(clip.start * 1000)}",
                        "src": record["set"],
                        "speaker": f"{record['set']}:{speaker}",
                        "audio": path.as_posix(),
                        "transcript": text,
                        "lang": utterance_lang(record["set"], text, lexicon.loanwords),
                        **vars(clip),
                    }
                )
    return pd.DataFrame(rows).drop_duplicates("clip_id")


def _stable_order(values: pd.Series) -> pd.Series:
    return values.map(lambda v: hashlib.sha1(str(v).encode()).hexdigest())


def assign_split(table: pd.DataFrame, fixed: dict | None = None) -> pd.Series:
    """Split whole speakers, per source, into roughly 70/15/15 of each source's clips."""
    split = pd.Series(index=table.index, dtype=object)
    fixed = fixed or {}
    for _, part in table.groupby("src"):
        sizes = part.groupby("speaker").size()
        speakers = _stable_order(sizes.index.to_series()).sort_values().index
        done = 0
        for speaker in speakers:
            middle = (done + sizes[speaker] / 2) / len(part)
            if middle < SPLIT_SHARES["train"]:
                name = "train"
            elif middle < SPLIT_SHARES["train"] + SPLIT_SHARES["val"]:
                name = "val"
            else:
                name = "test"
            name = fixed.get(speaker, name)
            split[part.index[part.speaker == speaker]] = name
            done += sizes[speaker]
    return split


def cap_speakers(table: pd.DataFrame, share: float = SPEAKER_CAP) -> pd.DataFrame:
    """Limit any one speaker to ``share`` of a class."""
    order = _stable_order(table.clip_id).sort_values().index
    table = table.loc[order]
    limit = (table.groupby("label").size() * share).clip(lower=1).astype(int)
    rank = table.groupby(["label", "speaker"]).cumcount()
    return table[rank < table.label.map(limit)]


def cap_proxy(table: pd.DataFrame) -> pd.DataFrame:
    """Per source and split, keep at most as many ordinary-speech positives as backchannels."""
    keep = table.source_rule != "proxy_onset"
    for (src, split), part in table.groupby(["src", "split"]):
        limit = int(((part.label == BACKCHANNEL)).sum())
        proxies = part[part.source_rule == "proxy_onset"]
        chosen = _stable_order(proxies.clip_id).sort_values().index[:limit]
        keep.loc[chosen] = True
    return table[keep]


def build(table: pd.DataFrame, fixed: dict | None = None) -> pd.DataFrame:
    """``fixed`` maps speakers to the split they already had, so a rebuild keeps them there."""
    table = cap_speakers(table)
    table = table.assign(split=assign_split(table, fixed))
    table = cap_proxy(table)
    return table.sort_values("clip_id")[COLUMNS].reset_index(drop=True)


def report(table: pd.DataFrame) -> str:
    counts = table.pivot_table(
        index=["src", "label", "source_rule"], columns="split", aggfunc="size", fill_value=0
    )
    speakers = table.groupby(["src", "split"]).speaker.nunique().unstack(fill_value=0)
    return f"clips\n{counts.to_string()}\nspeakers\n{speakers.to_string()}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--words", type=Path, default=WORDS_DIR / "words.jsonl")
    parser.add_argument("--out", type=Path, default=MANIFEST)
    args = parser.parse_args(argv)
    unpack()
    fixed = None
    if args.out.exists():
        old = pd.read_csv(args.out, usecols=["speaker", "split"])
        fixed = dict(zip(old.speaker, old.split, strict=True))
    table = build(candidates(args.words, Lexicon.load()), fixed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(report(table))


if __name__ == "__main__":
    main()
