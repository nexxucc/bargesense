# Metrics and baselines

## 1. Unit of evaluation
One clip = caller audio that starts while the agent is speaking, gold label `backchannel` (negative) or
`interruption` (positive). A system returns one decision per clip: STOP (`interruption`) or KEEP
(`backchannel` or `no_speech`). Every system gets the same audio (8 kHz simulated telephony, same noise seed).
Noise-only clips are a third set, scored separately; they never enter FSR, MIR or F1.

## 2. Metrics
- false_stop (FSR) = backchannel clips decided STOP / all backchannel clips.
- missed_interrupt (MIR) = interruption clips decided KEEP / all interruption clips (`no_speech` is a miss).
- f1 = F1 of the interruption class: 2TP / (2TP + FP + FN). FP = backchannel clips decided STOP.
- noise_false_stop = noise-only clips decided STOP / all noise-only clips (goes in `notes`).
- latency_ms = decision window + median compute ms. Window: N for the CNN, min_speech_ms T for the VAD rule,
  one VAD frame (32 ms) for VAD alone, the minimum active duration for the energy rule. Compute = single clip,
  a single CPU thread, including feature extraction and excluding model load, median over the test set; p95 goes in `notes`. The window counts from detected speech onset; the
  detector's own onset delay is common to all systems and excluded (state this wherever latency is reported).
- Never report MIR or recall without FSR.
- `noise_only` rows use NA for missed_interrupt and f1 (false_stop holds the noise false-stop rate there).
- Uncertainty: 95% CI by bootstrap over speakers (calls for `real_calls`; 1000 resamples) for FSR, MIR, f1 on test.
- Model vs baseline: paired bootstrap on the same clips.
- Shortcut check `duration_only`, reported next to the CNN: STOP if Silero-voiced ms within the first N ms after
  onset >= D; D tuned on val per N (D cannot exceed N).
- Seeds: a CNN rate is the mean of the per-seed rates. The bootstrap resamples speakers and averages the 3 seeds
  inside each resample (same for the paired difference). One result row per system x window x test_set; std in `notes`.
- Headline N: the smallest N whose val MIR is within 0.02 of the lowest val MIR over all N.
- F1 depends on class balance: report class counts with every table.

## 3. Systems
- (a) `silero`: Silero VAD, threshold 0.5, min_speech_duration_ms=0, min_silence_duration_ms=100,
  speech_pad_ms=0. STOP if any speech segment.
- (b) `silero_mindur`: same settings; STOP if a speech segment lasts >= T ms. Report T = 200 (pipecat
  start_secs), 250 (Silero default), 500 (LiveKit min_duration), plus T* tuned on val (§4), T in 100..1000 step 50.
  speech_pad_ms stays 0 so padding does not inflate durations.
  These borrow the frameworks' duration values only; they are not re-implementations of those frameworks.
- (c) `energy`: 32 ms frames, RMS in dBFS; STOP if frames above level L stay active for >= D ms.
  L and D tuned on val (§4). No VAD gate.
- Baselines (a)-(c) see the whole clip, so a qualifying segment may start late; their latency_ms is nominal.
- `bargesense` runs end to end as `Detector`: the Silero gate supplies the onset (never the gold onset); no speech
  => KEEP; the model sees the first N ms from that onset.
- `bargesense`: CNN, windows N in {200, 300, 400, 500, 600, 800, 1000} ms, one model per N (headline N chosen on val); 3 seeds (13, 17, 23), report mean and std, threshold θ on val.
- Word-count / phrase-list / ASR rules are not benchmarked (they need streaming ASR); say so in limitations.

## 4. Threshold selection (val only)
- Operating rule for every tunable system (θ, T*, L/D): among settings with val FSR <= 0.10, take the lowest
  val MIR (TurnBench uses the same 0.1 dev budget). If none qualifies, take the lowest val FSR and say so.
  This compares tuned systems at a matched false-stop budget.
- Freeze, then run test once per system. No setting is chosen from test or real-call results.
- Report for bargesense the val/test FSR-MIR curve against θ and the accuracy-latency curve against N.

## 5. Test sets (`test_set` field)
- `sim_test`: speaker-disjoint split of the open datasets (by source recording where there are no speaker ids), fixed-seed
  telephony copies, held-out noise files; also reported per source corpus.
- `real_calls`: audio-call-center-hindi clips; never used for training or tuning; small, so give raw counts.
- `noise_only`: noise clips without speech.
Result rows use the 13-field format; one row per system x window x test_set.
