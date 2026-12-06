# Labelling rules

## Taxonomy
Scope: only caller speech or sound that starts while the agent is speaking. The question is one bit:
should the agent yield the floor? Classes follow TurnBench (arXiv 2608.25218 Table II and §V-B).

| Label | Definition | Agent | Used as |
|---|---|---|---|
| `backchannel` | short listener signal that does not claim the floor (continuer, acknowledgement, short reaction): the whole utterance is backchannel tokens, repeats allowed ("haan haan") | keep talking | negative |
| `interruption` | utterance that claims the floor: stop request, correction, disagreement, question, new request | stop | positive |
| `noise` | no caller speech: line noise, cough, breath, background | keep talking | separate noise-only set, never in train positives |
| `exclude` | ambiguous, unintelligible, laughter only, other speaker, bad alignment | n/a | dropped |

Rules:
1. Decide on the whole utterance, not the first word: "haan lekin ruko" and "accha ek minute" are `interruption`.
2. `backchannel` needs every token in the backchannel list, no other speech continuing after it, and a short total
   duration (clip rule: 0.3-1.5 s).
3. Negative forms that correct the agent ("nahi", "na na") are `interruption`, never `backchannel`.
4. A "haan"/"ji" that answers a direct question is not separable from audio words alone; open datasets do not give
   the agent turn, so keep it as `backchannel` and state it as a limitation (cf. ECHO, arXiv 2609.17360).
5. Proxy classes: when interrupt-phrase utterances are too few, the first part of ordinary (non-backchannel) speech
   onsets may serve as a secondary positive. Mark them with a separate `source_rule` value in the manifest so results
   can be reported with and without them. These are proxies, not observed barge-ins.
6. Positives and negatives go through the same cutting, fading and noise steps.

## Keyword lists
Matching: NFC-normalise; drop `<...>` tags and punctuation; lower-case Latin; map chandrabindu to anusvara (ँ -> ं) and
drop nukta on BOTH the word and the list entry before comparing. A phrase entry matches consecutive tokens.

**Backchannel tokens** (utterance is `backchannel` only if EVERY token is here)
- Devanagari: हां हा हँ हम हम्म हम्म् हूं हुं हू उम्म ऊं आं अच्छा अछा जी हांजी ठीक है हे ओके ओक्के सही बिल्कुल ओहो
- Roman: haan han haa ha hmm hm mm mhm hmmm uhhuh uh-huh accha acha achha ji jee haanji theek thik hai ok okay okk yes yeah yep yup right sure
- "है"/"hai"/"हे" counts only directly after ठीक/theek/सही (a lone "है" is `exclude`).

**Interrupt phrases** (utterance whose FIRST token/phrase, or first after leading backchannel tokens, is here -> `interruption`)
- Devanagari: नहीं नही नई नइ ना रुको रुकिए रुकिये रुकें रुक सुनो सुनिए सुनिये सुनें एक मिनट / एक सेकंड / दो मिनट, लेकिन मगर पर (only after a backchannel token, or first), अरे नहीं, बस बस, गलत, मतलब नहीं, मेरी बात
- Roman: nahi nahin nai no nope ruko rukiye ruk wait stop suno suniye suniye-ga, ek minute / one minute / ek second, hold on, lekin magar but, excuse me, actually

**Excluded openers** (utterance made only of these, or backchannel + these -> `exclude`)
- Greetings: हलो हेलो हैलो नमस्ते नमस्कार hello hi namaste (call openings, not barge-ins)
- Yield invitations: बोलिए बोलें बताइए बताओ boliye bataiye
- Fillers alone: तो और अ आ ऊ ओ to aur uh um
- Any `<unintelligible>` in the utterance.

## Clip rules
- C1 Order of decision: excluded -> interrupt phrase -> all-backchannel -> proxy -> exclude.
- C2 `backchannel` (`source_rule=bc_utt`): whole utterance, 0.2-1.5 s, all backchannel tokens.
  `source_rule=bc_cut`: a backchannel token run cut from a longer utterance, allowed only if it is the utterance's
  final run or is followed by >= 0.3 s of silence, and has >= 0.2 s silence before it or starts the utterance.
- C3 `interruption` (`source_rule=int_phrase`): from the phrase onset to min(utterance end, onset + 1.5 s), >= 0.2 s.
- C4 Proxy positive (`source_rule=proxy_onset`): utterance with >= 2 tokens whose first token is in none of the three
  lists; first 1.5 s. Utterances that start with backchannel tokens and continue with other (non-interrupt) speech are `exclude`.
- C5 Boundaries: from the aligned word start - 0.05 s to word end + 0.05 s, never into a neighbouring word.
  Word-cut clips need alignment score >= 0.4. Whole-utterance clips from IndicVoices may use utterance bounds
  (trim leading/trailing silence), so they do not depend on alignment.
- C6 Balance: per source and split, cap proxy_onset at the count of backchannel clips; cap any one speaker at 5% of a class.
- C7 Report class x source x source_rule counts. HiACC (prompted Hinglish, very few isolated backchannels) must not be the
  only source of either class without that being stated; evaluation reports per source.
- C8 Splits are disjoint by speaker_id (IndicVoices speaker_id; HiACC PID = first 4 characters of the file name).
