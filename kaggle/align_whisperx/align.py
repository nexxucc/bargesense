"""Word-level timestamps with WhisperX on a Kaggle GPU.

Files that come with a transcript are force-aligned to it; the rest are first transcribed
with Whisper. Output: ``words.jsonl``, one JSON object per audio file:
``{"set", "audio", "text_source", "words": [{"word", "start", "end", "score"}]}``.

The Hindi conversation corpus is read straight from its parquet shards. Only utterances that
can yield a clip are aligned and exported: ``indicvoices.tar`` holds them as 8 kHz FLAC plus
``utterances.csv`` with one row per exported utterance.
"""

import csv
import io
import json
import random
import subprocess
import sys
import tarfile
import traceback
import unicodedata
from pathlib import Path

LIMIT = None  # number of files per set for a smoke run; None for all
ASR_MODEL = "large-v3"
LANGUAGE = "hi"
INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working/words.jsonl")
# dataset folder name -> short set name used locally under data/raw/
SETS = {"acc-hinglish": "acc-hinglish"}
INDIC_REPO = "dianavdavidson/indic_voices_only_conversation"
INDIC_REVISION = "05c1157fcf377ecc254a8b82491d60ab2132af33"
INDIC_SHARDS = [f"data/train-0000{i}-of-00029.parquet" for i in range(8)]
OTHER_SHARE = 0.2  # share of remaining utterances kept as ordinary-speech examples
# words that open or close an utterance worth exporting (backchannels and stop requests)
SEED_WORDS = """हां हा हँ हम हम्म हम्म् हूं हुं हू उम्म ऊं आं अच्छा अछा जी हांजी ठीक है हे ओके ओक्के सही बिल्कुल ओहो
haan han haa ha hmm hm mm mhm hmmm uhhuh uh-huh accha acha achha ji jee haanji theek thik hai ok
okay okk yes yeah yep yup right sure नहीं नही नई नइ ना रुको रुकिए रुकिये रुकें रुक सुनो सुनिए सुनिये
सुनें एक दो लेकिन मगर पर अरे बस गलत मतलब मेरी nahi nahin nai no nope ruko rukiye ruk wait stop suno
suniye one hold lekin magar but excuse actually"""


def find_set_roots():
    """Locate each attached dataset, whatever depth Kaggle mounts it at."""
    roots = {}
    for path in sorted(INPUT.rglob("*")):
        if path.is_dir() and path.name in SETS and SETS[path.name] not in roots:
            roots[SETS[path.name]] = path
    return roots


def load_transcripts(root):
    """Read ``name.wav, text`` lines from the transcript files of a dataset."""
    texts = {}
    for txt in root.rglob("*.txt"):
        for line in txt.read_text(encoding="utf-8", errors="replace").splitlines():
            name, sep, text = line.partition(",")
            if sep and name.strip().lower().endswith(".wav") and text.strip():
                texts[name.strip()] = text.strip()
    return texts


def normalise_word(word):
    word = unicodedata.normalize("NFD", word.lower()).replace("\u093c", "")
    word = unicodedata.normalize("NFC", word).replace("\u0901", "\u0902")
    return "".join(c for c in word if c == "-" or unicodedata.category(c)[0] in "LM")


def indic_jobs():
    """Yield ``(name, 16 kHz audio, text, table row)`` for utterances worth exporting."""
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    import torchaudio
    from huggingface_hub import hf_hub_download

    seeds = {normalise_word(w) for w in SEED_WORDS.split()}
    rng = random.Random(0)
    columns = ["audio_filepath", "text", "verbatim", "duration", "speaker_id", "gender", "state"]
    seen = 0
    for shard in INDIC_SHARDS:
        path = hf_hub_download(INDIC_REPO, shard, repo_type="dataset", revision=INDIC_REVISION)
        number = shard.split("-")[1]
        index = -1
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=columns):
            for row in batch.to_pylist():
                index += 1
                blob = row.pop("audio_filepath")["bytes"]
                text = (row.get("verbatim") or row.get("text") or "").strip()
                tokens = [normalise_word(t) for t in text.split() if not t.startswith("<")]
                tokens = [t for t in tokens if t]
                if not tokens:
                    continue
                keep = tokens[0] in seeds or tokens[-1] in seeds
                if not keep and rng.random() >= OTHER_SHARE:
                    continue
                audio, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
                audio = audio.mean(axis=1)
                if sr != 16000:
                    audio = torchaudio.functional.resample(torch.from_numpy(audio), sr, 16000).numpy()
                name = f"{number}_{index:05d}.flac"
                yield name, audio, text, {"audio": name, **row}
                seen += 1
                if LIMIT is not None and seen >= LIMIT:
                    return
        print(f"shard {number} read, {seen} utterances so far", flush=True)


def jobs():
    out = []
    for set_name, root in find_set_roots().items():
        texts = load_transcripts(root)
        for wav in sorted(root.rglob("*.wav")):
            out.append((set_name, root, wav, texts.get(wav.name)))
        print(f"{set_name}: {root} transcripts={len(texts)}", flush=True)
    return out if LIMIT is None else out[:LIMIT]


def align_one(whisperx, segments, align_model, meta, audio, device):
    aligned = whisperx.align(segments, align_model, meta, audio, device)
    return [
        {
            "word": w["word"],
            "start": float(w["start"]),
            "end": float(w["end"]),
            "score": float(w.get("score", 0.0)),
        }
        for seg in aligned["segments"]
        for w in seg.get("words", [])
        if "start" in w and "end" in w
    ]


def run_indic(whisperx, align_model, meta, device, out):
    """Align the exported utterances and pack their audio."""
    import soundfile as sf
    import torch
    import torchaudio

    folder = Path("/tmp/indicvoices")
    folder.mkdir(parents=True, exist_ok=True)
    rows, done, failed = [], 0, 0
    for name, audio, text, row in indic_jobs():
        try:
            segments = [{"text": text, "start": 0.0, "end": len(audio) / 16000}]
            words = align_one(whisperx, segments, align_model, meta, audio, device)
        except Exception:  # noqa: BLE001 - keep the utterance without word times
            failed += 1
            print(f"failed: {name}\n{traceback.format_exc()}", flush=True)
            words = []
        low = torchaudio.functional.resample(torch.from_numpy(audio), 16000, 8000).numpy()
        sf.write(folder / name, low.clip(-1, 1), 8000, subtype="PCM_16")
        rows.append(row)
        record = {"set": "indicvoices", "audio": name, "text_source": "transcript", "words": words}
        out.write(json.dumps(record, ensure_ascii=False) + "\n")
        done += 1
        if done % 1000 == 0:
            print(f"indicvoices done {done}", flush=True)
    with (folder / "utterances.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with tarfile.open("/kaggle/working/indicvoices.tar", "w") as tar:
        tar.add(folder, arcname="indicvoices")
    return done, failed


def run():
    import torch
    import whisperx

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute = "float16" if device == "cuda" else "int8"
    print(f"device={device} torch={torch.__version__}", flush=True)
    align_model, meta = whisperx.load_align_model(language_code=LANGUAGE, device=device)
    asr = None
    done = failed = 0
    with OUTPUT.open("w", encoding="utf-8") as out:
        for set_name, root, wav, text in jobs():
            try:
                audio = whisperx.load_audio(str(wav))
                if text:
                    source = "transcript"
                    segments = [{"text": text, "start": 0.0, "end": len(audio) / 16000}]
                else:
                    source = "asr"
                    if asr is None:
                        asr = whisperx.load_model(
                            ASR_MODEL, device, compute_type=compute, language=LANGUAGE
                        )
                    segments = asr.transcribe(audio, batch_size=8)["segments"]
                words = align_one(whisperx, segments, align_model, meta, audio, device)
                record = {
                    "set": set_name,
                    "audio": wav.relative_to(root).as_posix(),
                    "text_source": source,
                    "words": words,
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                done += 1
                if done % 200 == 0:
                    print(f"done {done}", flush=True)
            except Exception:  # noqa: BLE001 - one bad file must not end the run
                failed += 1
                print(f"failed: {wav.name}\n{traceback.format_exc()}", flush=True)
        done_indic, failed_indic = run_indic(whisperx, align_model, meta, device, out)
        done, failed = done + done_indic, failed + failed_indic
    print(f"finished: {done} aligned, {failed} failed", flush=True)
    if done == 0:
        raise SystemExit("nothing aligned")


if __name__ == "__main__":
    if "--worker" in sys.argv:
        run()
    else:
        # install first, then run in a fresh interpreter so the new libraries are imported
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "whisperx"], check=True)
        code = Path("/kaggle/working/_align_worker.py")
        source = Path(__file__).read_text() if "__file__" in globals() else None
        if source is None:
            run()
        else:
            code.write_text(source)
            subprocess.run([sys.executable, str(code), "--worker"], check=True)
            code.unlink()
