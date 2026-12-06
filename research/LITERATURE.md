# Literature: telling backchannels from interruptions

## 1. The problem
A voice agent that stops on any caller sound also stops on "haan", "hmm" or a cough. In Alibaba's deployed
customer-service system, only 11% of the barge-ins raised by a rule-based detector were real requests to
interrupt; the rest were false [1]. TurnBench, a hand-labelled benchmark of 30 hours of English dyadic
conversation, finds that interruption false positives are strongly dependent on conversation type and concentrate
where backchannels are common [2].

## 2. Definitions
TurnBench separates floor-taking interruptions from backchannels, which are listener vocalisations that do not
claim the floor regardless of duration; non-speech sounds are also negatives, and interruption attempts that fail
to take the floor are excluded from scoring because at onset they look like real ones [2]. A recent survey of
full-duplex systems frames the same decision as timing, user intent and required system response [3].
Words alone do not always settle the intent: the ECHO benchmark pairs identical overlap transcripts that require
opposite actions depending on the preceding dialogue [4]. BargeSense uses the caller audio only, so it cannot
resolve such cases.

## 3. Production practice
| System | Rule | Documented defaults |
|---|---|---|
| Silero VAD [5] | speech probability threshold plus minimum durations | threshold 0.5, minimum speech 250 ms |
| pipecat [6] | VAD start/stop timers; optional minimum word count while the bot speaks | confidence 0.7, start 0.2 s |
| LiveKit [7] | minimum speech duration and word count; resume after a false interruption | 0.5 s, 0 words, 2.0 s timeout |
| LiveKit adaptive mode [8] | hosted acoustic model separating barge-ins from backchannels | not published here |
| NVIDIA NeMo Labs voice agent [9] | Silero VAD, end-of-backchannel token and phrase list from ASR, word buffer | buffer of 2 words |

Duration rules are cheap but trade missed or late interruptions against false stops. Word and phrase rules need
streaming ASR. Smart-turn [10], although audio-native and multilingual, detects the end of a turn, which is a
different task.

## 4. Models
- **Barge-in verification.** An audio-only classifier built on pretrained speech representations improved F1 from
  73.6 to 79.1 over an audio-plus-ASR baseline and was 38% faster; its task is device-directedness [11].
  The Alibaba system combines audio, text and timing and reports F1 rising from 78.52 (text and audio encoders)
  to 88.67 with all additions [1]. These numbers use different data and tasks and are not comparable with ours.
- **Target-speaker VAD.** FireRedChat reports a false barge-in rate of 10.2% at 170 ms (time to 90% accuracy),
  against 33.4% at 140 ms for its LiveKit configuration; the target is other speakers and noise, not backchannels [12].
- **Turn-taking prediction.** Voice Activity Projection predicts both speakers' future activity from dialogue audio
  [13] and is the strongest system on TurnBench [2]. It can run on a CPU: with 1 s of context, the reported balanced
  accuracy is 76.16% at 14.61 ms per frame [14]. Models trained on one language transfer poorly to others, while a
  multilingual model matches monolingual ones; flattening pitch had a minor overall effect [15].
- **Large audio and dialogue models.** Judged turn-taking is weak: systems interrupt too aggressively and rarely
  backchannel [16]. Three of four systems in ECHO, a Chinese diagnostic benchmark, keep the floor on fewer than 13% of backchannels [4].
  An LLM-based detector reduces a combined error-and-delay penalty on real dialogues at higher model cost [17].

## 5. Evaluation practice
- Report false positives on backchannels with recall. Interruption accuracy alone overstates reliability [4].
- Report delay with error rates [2][12][17]. On TurnBench, Voice Activity Projection reaches 0.945 interruption
  recall at 0.107 false positive rate, with 994 ms median latency. SmartTurn v3 commits in 159 ms but recovers only
  0.107 of interruptions. OpenAI's server VAD fires on 0.458 of negative spans [2].
- Fix the operating point on development data under a false positive budget (TurnBench uses 0.1 on dev) [2].

## 6. Consequences for BargeSense
1. Positive class: interruption. Headline errors: false-stop rate and missed-interruption rate, together with
   decision window plus compute time.
2. Baselines: Silero VAD alone, Silero VAD with a minimum duration (200, 250, 500 ms and a value tuned on
   validation), and an energy threshold.
3. Sweep the decision window, because an interruption's onset resembles a backchannel [2].
4. Tune every system on validation at the same false-stop budget.
5. State the limits: no agent-side context, no ASR baselines, simulated telephony, labels from keyword rules.

We did not find, in a brief search, an open Hindi or Hinglish benchmark for this decision. That is not evidence
that none exists.

## References
1. Lin et al., Duplex Conversation, KDD 2022. https://arxiv.org/abs/2205.15060
2. Jiang et al., TurnBench, 2026. https://arxiv.org/abs/2608.25218
3. Lu et al., A Survey of Full-Duplex Spoken Dialogue Systems, 2026. https://arxiv.org/abs/2606.19453
4. Zhao et al., Same Words, Different Actions (ECHO), 2026. https://arxiv.org/abs/2609.17360
5. Silero VAD source. https://github.com/snakers4/silero-vad
6. pipecat source. https://github.com/pipecat-ai/pipecat
7. LiveKit turn handling options. https://docs.livekit.io/reference/agents/turn-handling-options/
8. LiveKit adaptive interruption handling. https://docs.livekit.io/agents/logic/turns/adaptive-interruption-handling/
9. NVIDIA NeMo Labs Voice Agent, turn taking and backchannels. https://docs.nvidia.com/nemo/labs-voice-agent/about/core-concepts/speech-pipeline/turn-taking-backchannels.md
10. Smart Turn. https://github.com/pipecat-ai/smart-turn
11. Bekal et al., Device Directedness with Contextual Cues, 2022. https://arxiv.org/abs/2211.13280
12. FireRed Team, FireRedChat, 2025. https://arxiv.org/abs/2509.06502
13. Ekstedt and Skantze, Voice Activity Projection, Interspeech 2022. https://arxiv.org/abs/2205.09812
14. Inoue et al., Real-time Turn-taking Prediction Using VAP, 2024. https://arxiv.org/abs/2401.04868
15. Inoue et al., Multilingual Turn-taking Prediction Using VAP, 2024. https://arxiv.org/abs/2403.06487
16. Arora et al., Talking Turns, ICLR 2025. https://arxiv.org/abs/2503.01174
17. Xia et al., Semantic-Aware Interruption Detection, 2026. https://arxiv.org/abs/2603.24144
