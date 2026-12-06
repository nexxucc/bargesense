# Results

Every number below comes from the `sim_test` rows in `artifacts/results/rows.csv`, or from
`artifacts/results/preds_test.csv` via `research/analyse.py`. Intervals are 95%, bootstrapped over speakers.
Latency is the decision window plus median compute (about 40 ms p95, one CPU thread); onset-detector delay is
common to all systems and excluded. There is no real-call test set (the 3-call set was dropped, see
`research/DATA_AUDIT.md`), so everything here is on simulated 8 kHz calls.

## Test set

`sim_test`: 469 backchannel and 586 interruption clips from held-out speakers, laid on noise files not used in
training (clip rules and counts in `docs/LABELS.md` and `research/DATA_AUDIT.md`).

| Interruption source rule | Clips | Share |
|---|---|---|
| int_phrase (a stop or objection phrase) | 117 | 20% |
| proxy_onset (first 1.5 s of a longer utterance) | 469 | 80% |

Backchannels are all `bc_utt` (469). Hinglish contributes 6 test clips (all interruptions), so per-language
claims cannot be made: this is an IndicVoices Hindi result.

## Main comparison (sim_test, pooled)

| System | Window / T (ms) | False-stop | Missed-interruption | F1 | Latency (ms) |
|---|---|---|---|---|---|
| Silero VAD (raw) | 32 | 1.000 | 0.000 | 0.714 | 65 |
| Silero + min speech 200 ms | 200 | 0.966 | 0.000 | 0.721 | 233 |
| Silero + min speech 500 ms | 500 | 0.382 | 0.034 | 0.851 | 533 |
| Silero + min speech 700 ms (tuned) | 700 | 0.162 | 0.101 | 0.887 | 733 |
| Energy rule | 352 | 0.128 | 0.527 | 0.600 | 352 |
| Duration only | 600 | 0.309 | 0.096 | 0.841 | 632 |
| Duration only | 800 | 0.154 | 0.140 | 0.868 | 832 |
| **BargeSense CNN** | 500 | 0.173 | 0.067 | 0.901 | 535 |
| **BargeSense CNN (headline)** | 600 | 0.200 | 0.046 | 0.903 | 636 |
| **BargeSense CNN** | 800 | 0.205 | 0.036 | 0.906 | 837 |

CNN rows are the mean of 3 seeds; intervals for the headline row: false-stop 0.159-0.244, missed 0.030-0.063,
F1 0.876-0.925. Raw Silero stops on every backchannel (false-stop 1.000) because any speech counts as a barge-in.

## Paired differences (speaker bootstrap, CNN minus baseline)

| Comparison | False-stop | Missed-interruption |
|---|---|---|
| CNN 600 vs duration-only 600 | -0.110 [-0.156, -0.065] | -0.050 [-0.071, -0.030] |
| CNN 800 vs duration-only 800 | +0.051 [+0.010, +0.089] | -0.104 [-0.127, -0.082] |
| CNN 800 vs Silero tuned 700 | +0.043 [+0.001, +0.082] | -0.065 [-0.084, -0.046] |
| CNN 600 vs Silero min-speech 500 | -0.185 [-0.242, -0.133] | +0.012 [-0.008, +0.031] |

At 600 ms the CNN beats the duration-only rule on both error rates. At 800 ms it trades 4-5 points more false
stops for 6-10 points fewer missed interruptions. In both cases the margin over a tuned Silero duration gate is
a few points, not a large gap.

## Window sweep

![sim_test operating points](figures/fsr_mir.png)
![window sweep with intervals](figures/window_sweep.png)

False-stop rises and missed-interruption falls as the window grows: 200 ms gives 0.114 / 0.223, 300 ms
0.104 / 0.161, 400 ms 0.151 / 0.087, 600 ms 0.200 / 0.046, 1000 ms 0.223 / 0.040. Beyond 600 ms the gain in
missed interruptions is small (0.046 to 0.036 at 800 ms) while latency grows by 200 ms.

## Where it fails

By source rule (error share, CNN 600 / duration-only 600 / Silero tuned 700):

| Source rule | n | CNN | Duration only | Silero tuned |
|---|---|---|---|---|
| bc_utt (false stop) | 469 | 0.200 | 0.309 | 0.162 |
| int_phrase (missed) | 117 | 0.028 | 0.085 | 0.043 |
| proxy_onset (missed) | 469 | 0.050 | 0.098 | 0.115 |

By SNR band, CNN at 600 ms: false-stop 0.255 (0-5 dB), 0.222 (5-10), 0.203 (10-15), 0.102 (15-20); missed-interruption
0.084, 0.034, 0.034, 0.032. Noise hurts backchannel rejection most.
Noise-only segments (500 clips): the CNN stops on 6.1% at 600 ms, Silero raw on 13.6%.

## Limits (read before quoting any number)

1. **Duration is a shortcut, and it nearly works.** A rule that only measures speech length reaches F1 0.868 at
   800 ms, close to the CNN's 0.906. The CNN's edge over it is real but modest.
2. **80% of interruption test clips are `proxy_onset`**: the first 1.5 s of a longer utterance, not an observed
   barge-in. The label means "started a long turn", which is partly what the model learned. The `no_proxy` rows
   (backchannels vs `int_phrase` only) give CNN F1 0.701 at 600 ms because the 117 positives are few against 469
   negatives; they show false stops dominate there.
3. **The negative class is single-word answers and acknowledgements in isolation.** A "haan" that answers a
   question is not a backchannel, and no agent-turn context is modelled.
4. **Simulated calls only.** 8 kHz resampling and DEMAND noise are not a real telephone channel; no real-call
   check exists.
5. Hinglish has 6 test clips. The Hinglish claim rests on the training data, not on a test result.
6. Label precision (transcript-level audit of 150 training-set clips): bc_utt about 100%, bc_cut about 70%,
   int_phrase about 88%; see `research/DATA_AUDIT.md`.

## Confusion by source (CNN, 600 ms, all 3 seeds pooled)

| Source | Class | Predictions | Wrong |
|---|---|---|---|
| indicvoices | backchannel | 1407 | 0.200 (false stop) |
| indicvoices | interruption | 1740 | 0.047 (missed) |
| acc-hinglish | interruption | 18 | 0.000 |

acc-hinglish has no test backchannels, so its false-stop rate cannot be measured.

## Error examples (CNN 600 ms, wrong on every seed; p = mean p_interrupt)

False stops (backchannel judged an interruption). All four are short acknowledgements spoken with enough
energy or length to look like a turn start:

| Clip id | Text | p | SNR (dB) |
|---|---|---|---|
| indicvoices:00000_01796:0 | ठीक है | 0.94 | 10.3 |
| indicvoices:00005_04143:32 | हां हां ठीक है | 0.94 | 9.4 |
| indicvoices:00007_00058:40 | ठीक है | 0.97 | 5.9 |
| indicvoices:00006_01661:40 | अच्छा अच्छा | 0.97 | 12.5 |

Missed interruptions (interruption judged a backchannel). Three of five are `proxy_onset` clips that start
with an acknowledgement word, so the label and the audio disagree with the intent:

| Clip id | Rule | Text (start) | p | SNR (dB) |
|---|---|---|---|---|
| indicvoices:00004_02080:10 | proxy_onset | अच्छा अच्छा तो ना इसमें... | 0.03 | 18.5 |
| indicvoices:00006_03225:0 | int_phrase | नहीं गहना आप फिर बताएंगे... | 0.04 | 2.1 |
| indicvoices:00002_02725:472 | proxy_onset | रीसिव रीसिव जी कल ही... | 0.04 | 4.8 |
| indicvoices:00005_02079:30 | proxy_onset | मक्का अभी मक्का में... | 0.05 | 5.8 |
| indicvoices:00004_04199:191 | proxy_onset | आप कौन से कौन से दिन... | 0.05 | 4.3 |

Four of the five missed clips are below 6 dB SNR, matching the SNR trend above.

7. **Where duration-only wins.** At windows of 800 ms and above, a duration rule has lower false-stop than the
   CNN (0.154 vs 0.205 at 800 ms); the CNN keeps the advantage only on missed interruptions (0.036 vs 0.140).
