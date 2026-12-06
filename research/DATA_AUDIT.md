# Data audit (2026-12-06)

Counts marked "sample" come from a partial look and are estimates, not corpus totals.

## Sources considered
| Ref | Verdict | Reason |
|---|---|---|
| Kaggle `sarty077/asr-hindi` | rejected | 11 files: a Whisper checkpoint and tokenizer, no audio |
| HF `equal-ai/conversational_hindi` | rejected | no licence stated; transcripts name a commercial data vendor |
| HF `SPRINGLab/IndicVoices-R_Hindi` | not used | enhanced audio; shards of about 4.6 GB |
| HF `dianavdavidson/indic_voices_only_conversation` | **used** | conversational Hindi, speaker IDs, many isolated acknowledgements |
| Kaggle `saisumathappala/acc-hinglish` | **used** | Hinglish; few backchannels |
| Kaggle `infobayai/audio-call-center-hindi` | rejected | see below |

## IndicVoices conversation subset (first 8 train shards)
- Columns: audio (16 kHz mono), `text`, `verbatim` (Devanagari, `<unintelligible>` tags), `duration`, `speaker_id`, `gender`, `state`.
- Whole repository: 123,252 train utterances. First 8 shards: about 34,000.
- Sample of 2,100 rows spread over those shards: 114 speakers (the full 8 shards hold at least that many); mean duration 3.7 s; 693 rows (33%) at most 1.5 s.
- 248 rows (12%) are short utterances made only of acknowledgement tokens. Most frequent: जी 69, हाँ 54, अच्छा 29, ठीक है 24, जी जी 17.
- 49 rows (2.3%) start with an interrupt word.
- Estimate for 34,000 rows: about 4,000 backchannel utterances and 800 interrupt-word starts. Most interruption clips will therefore be proxy onsets.

## HiACC adult (full count)
- 3,318 WAV files, 3.2 hours, 16 kHz mono, 23 speakers in `speaker_info.csv`; speaker ID = first 4 characters of the file name.
- Transcripts mix Devanagari and Latin script (32,594 tokens, 16,197 starting with a Devanagari character).
- Token counts: अच्छा 57, okay 30, yeah 19, yes 18, हां 11, ok 9, हाँ 5, जी 4, ठीक 3, hmm 1; नहीं 92, no 6, लेकिन 3, but 61, पर 144, wait 1, stop 0, रुको 0, सुनिए 0.
- Prompted speech (questions, stories), so these tokens are mostly not backchannels. नहीं and पर are mostly ordinary negation and "on".

## InfoBay call-centre sample
- 3 calls of 12.8 to 13.4 minutes, 8 kHz, one file per speaker label (4 labels in call 1, 2 in calls 2 and 3). No transcripts.
- Each file is digital zero for 43% to 92% of samples. With Silero VAD, summed overlap between any two speakers is at most 1.2 s per call.
- This is consistent with tracks separated from a mixed recording (an inference; the dataset page calls them dual-channel). Overlapping caller speech is essentially absent, so no real barge-in test set can be built from it. No real-call result is reported.

## Risks
- Source confound: if one class comes mostly from one corpus the model can learn the recording channel. Report class by source.
- Duration shortcut: backchannel clips are short. Compare against a duration-only baseline.
- Keyword labels carry no agent-turn context; "हाँ" as an answer is counted as a backchannel.
- No labels have been checked by ear.

## Label audit of `data/clips/manifest.csv` (G2)
Method: 150 IndicVoices clips (40 bc_utt, 40 bc_cut, 40 int_phrase, 30 proxy_onset; seed 7), read by transcript, with duration, alignment score and RMS energy. No clip was listened to, so "precision" below means precision against the transcript, not by ear.

Manifest (IndicVoices + HiACC): 8,649 clips; backchannel 3,937 (bc_utt 3,108, bc_cut 820 IndicVoices + 9 HiACC), interruption 4,712 (int_phrase 843, proxy_onset 3,869). Speakers per class: 605 backchannel, 626 interruption.

| source_rule | n checked | plausible by transcript | findings |
|---|---|---|---|
| bc_utt | 40 | 40 | all tokens in the list, 0.22 to 0.90 s, no silent clip (RMS 0.008 to 0.275). Alignment score is 0 because these use whole-utterance bounds. |
| bc_cut | 40 | about 28 (estimate) | the post-word gap rule holds: for all 820 cuts the gap after the word is at least 0.3 s (median 0.60 s). But 87% sit at the start of a longer utterance and 93% have more than 3 tokens. About 12 of 40 read as answers or turn starts ("हां मेरा नाम कमल पांचाल है", "जी मैम ये मेडिकल स्टोर पे फोन लगा है"), which is the "haan as an answer" limitation. |
| int_phrase | 40 | 35 | 5 false: "नई" meaning "new" (2), "ना" as a tag particle cut from "ठीक है ना ..." (2), a 0.29 s "पर डे" clip. Across the set the first words are नहीं 429, नही 71, लेकिन 74, नइ 61, ना 53, नई 47, पर 27, अरे 17, सुनिए 9. नई, ना and पर are the risky ones (about 127 clips). Most clips are whole sentences that start with "no" (answers in dialogue), not observed barge-ins. |
| proxy_onset | 30 | n/a | ordinary statements and questions; correct by construction, but they are not interruptions. Several are short (0.37 to 0.54 s, e.g. "चार बजे", "हव जी"). |

Estimated precision against the transcript: bc_utt about 100%, bc_cut about 70%, int_phrase about 88%, proxy_onset not applicable. These are rough estimates from a 40-clip sample per class.

### Problems for training and evaluation
1. **Duration shortcut.** Clip length separates the classes: backchannel median 0.42 s (mean 0.49), interruption median 1.50 s (mean 1.36, capped at 1.5). Compare against `duration_only`. Because the model reads the first N ms of speech, crop both classes to the same first N ms; pad with background noise, never digital zeros.
2. **Source confound.** HiACC supplies only 62 clips (53 interruption, 9 backchannel). Report IndicVoices-only numbers as the headline; HiACC is not a usable Hinglish test of backchannels.
3. **Mostly proxy positives.** 3,869 of 4,712 interruption clips are proxy_onset; only 843 are keyword-based. Report with and without proxies, as labels.md requires.
4. Suggested fix: drop `नई` and utterance-internal `ना` as interrupt starters (about 100 clips), and drop int_phrase clips shorter than 0.3 s with alignment score below 0.5.

## Hindi vs Hinglish

**Rule.** A clip is `hinglish` if its source utterance has a Latin-script word (2+ letters), a token from the curated Devanagari loanword list (`configs/hinglish_loanwords.txt`, about 340 English-origin tokens such as ओके, रेट, टाइम, डिस्काउंट), or the clip comes from acc-hinglish. Otherwise it is `hindi`. Names and `<unintelligible>` do not count. Address terms (सर, मैम, मैडम) are on the list; a stricter variant without them is shown in the last column.

**Estimated counts on the current manifest (6,973 clips; estimated before the `lang` column was added).**

| class | split | clips | hinglish | share | without address terms |
|---|---|---|---|---|---|
| backchannel | train | 2097 | 77 | 4% | 77 |
| backchannel | val | 542 | 22 | 4% | 22 |
| backchannel | test | 469 | 8 | 2% | 8 |
| interruption | train | 2629 | 992 | 38% | 819 |
| interruption | val | 650 | 256 | 39% | 219 |
| interruption | test | 586 | 226 | 39% | 205 |

**Consequences.**
- Language is confounded with class: 97% of hinglish test clips are interruptions. With only 8 hinglish backchannels in test, a per-language false-stop rate is not measurable. Per-language missed-interrupt (n=226) is.
- Hinglish backchannels are almost only ओके (250 utterance-initial, 77 as the whole utterance), plus यस (11) and येस (2). Utterance-initial वेट, स्टॉप, होल्ड, एक्सक्यूज़, राइट and श्योर occur 0 times in 22.8k IndicVoices utterances; नो 4, बट 2, वन 3, एक्चुअली/एक्चुली 2, सॉरी 1. The new interrupt phrases are added for completeness and will not move the numbers.
- The label is set at utterance level, but a clip covers only the onset, so some hinglish clips may not contain the English word in their audio. Word timings in `words.jsonl` can check this.

**Transcript audit (50 random hinglish IndicVoices clips, seed 1).** All 50 contain an English-origin token (rate, time, discount, charge, teacher, order forms). In at least 4 the only trigger is सर or मैडम as an address term, and one use of सर ("ये आप का सर दुकान") is ambiguous. Mix: 37 proxy_onset, 7 int_phrase, 6 backchannel (ओके forms). The rule mostly catches commerce and service vocabulary, so "Hinglish" here means code-mixed shop and service calls, not conversational English. Audio was not listened to; this is a transcript-level check.
