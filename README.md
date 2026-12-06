# BargeSense

**Backchannel vs interruption detection for Hindi phone calls.**
Demo and write-up: https://bargesense.vansh.runs-on.dev

When a caller makes a sound while a voice agent is talking, the agent has to decide whether to stop.
Backchannels such as "haan", "hmm" and "accha" mean *keep going*; interruptions such as "nahi, ruko" or
"ek minute" mean *stop*. A voice activity detector (VAD) only knows that someone spoke, so a VAD-triggered
agent stops on every backchannel. BargeSense is a small CNN on log-mel features that makes the
keep-going-or-stop decision from the first few hundred milliseconds of caller audio, on 8 kHz
telephone-quality speech.

## Results

Simulated 8 kHz calls, held-out speakers, noise files not seen in training
(469 backchannel and 586 interruption clips). The CNN rows are the mean of 3 seeds; the window and
threshold were chosen on the validation split only. Full tables, intervals and error analysis:
[`research/RESULTS.md`](research/RESULTS.md); raw rows: [`artifacts/results/rows.csv`](artifacts/results/rows.csv).

| System | Decision after (ms) | False-stop rate | Missed-interruption rate | F1 |
|---|---|---|---|---|
| Silero VAD (stop on any speech) | 32 | 1.000 | 0.000 | 0.714 |
| Silero VAD + min speech 250 ms (Silero default) | 250 | 0.955 | 0.000 | 0.724 |
| Silero VAD + min speech 500 ms | 500 | 0.382 | 0.034 | 0.851 |
| Silero VAD + min speech 700 ms (tuned on val) | 700 | 0.162 | 0.101 | 0.887 |
| Energy rule | 352 | 0.128 | 0.527 | 0.600 |
| Duration only (speech still going after N ms) | 600 | 0.309 | 0.096 | 0.841 |
| **BargeSense CNN** | 400 | 0.156 | 0.078 | 0.901 |
| **BargeSense CNN** | 500 | 0.170 | 0.070 | 0.900 |
| **BargeSense CNN (shipped, 600 ms)** | 600 | 0.193 | 0.044 | 0.906 |

- **False-stop rate**: share of backchannels that would make the agent stop. **Missed-interruption
  rate**: share of interruptions it would talk over. Definitions: [`docs/METRICS.md`](docs/METRICS.md).
- At 500 ms the CNN stops on 17% of backchannels where the same-latency Silero rule stops on 38%, while
  missing a similar share of interruptions (7.0% vs 3.4%).
- The **duration-only baseline** checks that the model is not just measuring how long the caller
  speaks: at 600 ms the CNN is better on both error rates (paired speaker bootstrap in RESULTS.md).
  At 800 ms and longer, duration alone has fewer false stops than the CNN (0.153 vs 0.200), while the
  CNN still misses far fewer interruptions (0.040 vs 0.140).
- Decision latency = audio window + compute; compute is about 40 ms (p95) on one CPU thread. The VAD's
  own onset delay is the same for every system and is not included.

### Hindi vs Hinglish

Every clip is tagged *hinglish* if its transcript contains English words (Latin script or a listed
Devanagari loanword such as ओके, वेट, टाइम; 340 words, [`research/RESULTS.md`](research/RESULTS.md)) or it
comes from the Hinglish dataset, and *hindi* otherwise. Same models and thresholds, 600 ms window:

| Test subset | Backchannel / interruption clips | BargeSense false-stop | BargeSense missed-interruption | Silero + 700 ms missed | Duration-only missed |
|---|---|---|---|---|---|
| Hindi | 461 / 356 | 0.185 | 0.051 | 0.126 | 0.089 |
| Hinglish | 8 / 230 | not measurable (n = 8) | **0.033** | 0.060 | 0.104 |

Code-mixed interruptions ("wait", "actually", "one minute" inside Hindi speech) are caught at least as
well as Hindi ones. Hinglish backchannels are rare in the source data, so the Hinglish false-stop rate
cannot be estimated from this test set.

## How it works

```
caller audio ─► 8 kHz mono ─► Silero VAD (speech onset) ─► first N ms ─► log-mel (40 bins)
             ─► small CNN ─► P(interruption) ≥ θ ? STOP : KEEP TALKING
```

**Data.** Clips come from open Hindi conversational speech (AI4Bharat IndicVoices) and Hinglish speech
(HiACC), labelled automatically:
1. WhisperX (run on a Kaggle T4) gives word-level timestamps for every utterance
   ([`kaggle/align_whisperx/`](kaggle/align_whisperx/)).
2. Keyword rules ([`docs/LABELS.md`](docs/LABELS.md), [`configs/labels.yaml`](configs/labels.yaml)) mark
   whole utterances made only of backchannel tokens as *backchannel*, and utterances starting with a stop
   phrase, or the onset of ordinary longer speech, as *interruption*.
3. Speakers never cross the train / validation / test split. A transcript-level audit of 150 clips is
   in [`research/DATA_AUDIT.md`](research/DATA_AUDIT.md).

**Phone simulation.** Each clip is resampled to 8 kHz, embedded in a real noise recording (DEMAND) at a
random signal-to-noise ratio and gain, and cut to a fixed window from speech onset, so clip length cannot
leak the label.

**Model.** A small CNN over a 40-bin log-mel spectrogram (8 kHz, 25 ms windows, 10 ms hop), trained on
CPU with SpecAugment-style masking; one model per decision window N ∈ {200, 300, 400, 500, 600, 800,
1000} ms and three seeds each. The shipped checkpoint is
[`artifacts/bargesense.pt`](artifacts/bargesense.pt) (600 ms window).

## Limitations

- **Simulated calls only.** No real call-centre recordings with labelled barge-ins were available;
  telephone conditions are simulated.
- **Automatic labels.** Labels come from transcripts and keyword rules, not from listening. About 80%
  of the interruption clips are onsets of ordinary speech rather than explicit stop phrases, so the
  model mostly learns *backchannel vs any other speech*.
- **Few Hinglish backchannels.** 230 of the 586 test interruptions are Hinglish, but only 8 of the 469
  backchannels are, so the Hinglish false-stop rate is not reported.
- **No dialogue context.** A "haan" that answers a question and a "haan" that only acknowledges sound
  alike; telling them apart needs the conversation, not just the audio.

## Repository

```
src/bargesense/      data pipeline (download, label, clips, augment), features, model, train, eval,
                     baselines (Silero VAD, Silero + min duration, energy, duration only), infer
kaggle/              WhisperX alignment kernel
configs/             training and labelling configuration
app/                 Gradio demo for local use, ONNX export script
site/                hosted demo: in-browser ONNX inference (onnxruntime-web) + write-up
research/            literature review, data audit, results and figures
docs/                labelling rules, metrics, datasets and licences
tests/               unit tests (make check)
```

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). Datasets are not redistributed; see
[`docs/DATASETS.md`](docs/DATASETS.md).

```sh
uv sync                                     # CPU-only PyTorch
make check                                  # lint + tests
uv run python -m bargesense.data.download   # Kaggle datasets (needs a Kaggle API token)
# word timestamps: push kaggle/align_whisperx with `kaggle kernels push`, then fetch its output
uv run python -m bargesense.data.clips      # labelled, speaker-disjoint clip manifest
uv run python -m bargesense.train           # one model per window and seed
make eval                                   # all systems on the test set -> artifacts/results/
uv run --extra app python app/app.py        # Gradio demo on localhost
```

## Credits

IndicVoices (AI4Bharat, CC BY 4.0), HiACC (CC BY 4.0) and DEMAND (CC BY 4.0); full citations in
[`docs/DATASETS.md`](docs/DATASETS.md). Background reading in
[`research/LITERATURE.md`](research/LITERATURE.md).
