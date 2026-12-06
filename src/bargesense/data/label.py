"""Keyword labelling of aligned utterances into candidate clips.

Order of decision per utterance: excluded, interrupt phrase, all backchannel, ordinary speech
(secondary positive), otherwise dropped. Short backchannel runs can also be cut out of longer
utterances. Lists live in ``configs/labels.yaml``.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import yaml

LABEL_CONFIG = Path("configs/labels.yaml")
BACKCHANNEL, INTERRUPTION = "backchannel", "interruption"
PAD_S = 0.05
MIN_CLIP_S, MAX_CLIP_S = 0.2, 1.5
MIN_SCORE = 0.4
RUN_GAP_BEFORE_S, RUN_GAP_AFTER_S = 0.2, 0.3
SHORT_PHRASE_S, SHORT_SCORE = 0.3, 0.5


def normalise_token(word: str) -> str:
    """Lower-case, drop punctuation and nukta, write chandrabindu as anusvara."""
    word = unicodedata.normalize("NFD", word.lower()).replace("़", "")
    word = unicodedata.normalize("NFC", word).replace("ँ", "ं")
    return "".join(c for c in word if unicodedata.category(c)[0] in "LMN")


def tokenise(text: str) -> list[str]:
    tokens = (normalise_token(t) for t in text.split() if not t.startswith("<"))
    return [t for t in tokens if t]


def load_loanwords(path: str | None) -> frozenset:
    if not path or not Path(path).exists():
        return frozenset()
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return frozenset(t for t in (normalise_token(line.strip()) for line in lines) if t)


_LATIN_TOKEN = re.compile(r"[A-Za-z]{2,}")


def utterance_lang(src: str, text: str, loanwords: frozenset) -> str:
    """``hinglish`` for the Hinglish corpus or an utterance with a Latin token or loanword."""
    if src == "acc-hinglish":
        return "hinglish"
    for raw in text.split():
        if raw.startswith("<"):
            continue
        if _LATIN_TOKEN.search(raw) or normalise_token(raw) in loanwords:
            return "hinglish"
    return "hindi"


@dataclass(frozen=True)
class Lexicon:
    backchannel: frozenset
    particles: frozenset
    particle_after: frozenset
    interrupt: tuple  # tuple of token tuples, longest first
    excluded: frozenset
    tag_particles: frozenset
    loanwords: frozenset = frozenset()

    @classmethod
    def load(cls, path: Path = LABEL_CONFIG) -> Lexicon:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

        def words(key: str) -> frozenset:
            return frozenset(tokenise(raw[key]))

        phrases = {tuple(tokenise(str(p))) for p in raw["interrupt"]}
        return cls(
            words("backchannel"),
            words("particles"),
            words("particle_after"),
            tuple(sorted(phrases, key=len, reverse=True)),
            words("excluded"),
            words("tag_particles"),
            load_loanwords(raw.get("hinglish_loanwords_file")),
        )

    def backchannel_flags(self, tokens: list[str]) -> list[bool]:
        flags = []
        for i, token in enumerate(tokens):
            flag = token in self.backchannel
            if token in self.particles:
                flag = i > 0 and tokens[i - 1] in self.particle_after
            flags.append(flag)
        return flags

    def interrupt_at(self, tokens: list[str], index: int) -> bool:
        return any(tuple(tokens[index : index + len(p)]) == p for p in self.interrupt)


@dataclass
class Token:
    text: str
    start: float | None = None
    end: float | None = None
    score: float = 0.0


@dataclass
class Clip:
    start: float
    end: float
    word: str
    label: str
    source_rule: str
    score: float


def match_times(text: str, words: list[dict]) -> list[Token]:
    """Give each transcript token the times of the next aligned word with the same spelling."""
    aligned = [(normalise_token(w["word"]), w) for w in words]
    tokens, cursor = [], 0
    for text_token in tokenise(text):
        token = Token(text_token)
        for j in range(cursor, min(cursor + 3, len(aligned))):
            if aligned[j][0] == text_token:
                w = aligned[j][1]
                token = Token(text_token, w["start"], w["end"], w["score"])
                cursor = j + 1
                break
        tokens.append(token)
    return tokens


def _cut(
    tokens: list[Token], first: int, last: int, label: str, rule: str, cap: bool
) -> Clip | None:
    """Clip over ``tokens[first..last]``, padded but never reaching into a neighbouring word.

    With ``cap`` the clip is truncated to the maximum length; otherwise an over-long clip is
    rejected. The words at both ends (only the first one if capped) must be well aligned.
    """
    head, tail = tokens[first], tokens[last]
    if head.start is None or head.score < MIN_SCORE:
        return None
    if cap:
        timed = [t.end for t in tokens[first : last + 1] if t.end is not None]
        end_time = max(timed)
    else:
        if tail.end is None or tail.score < MIN_SCORE:
            return None
        end_time = tail.end
    previous = [t.end for t in tokens[:first] if t.end is not None]
    following = [t.start for t in tokens[last + 1 :] if t.start is not None]
    start = max(head.start - PAD_S, max(previous, default=0.0), 0.0)
    end = end_time + PAD_S
    if following:
        end = min(end, following[0])
    if cap:
        end = min(end, start + MAX_CLIP_S)
    if not MIN_CLIP_S <= end - start <= MAX_CLIP_S + 1e-6:
        return None
    used = [t.score for t in tokens[first : last + 1] if t.start is not None]
    score = sum(used) / len(used)
    if score < MIN_SCORE:
        return None
    word = " ".join(t.text for t in tokens[first : last + 1])
    return Clip(round(start, 3), round(end, 3), word, label, rule, round(score, 3))


def _backchannel_runs(tokens: list[Token], flags: list[bool]) -> list[Clip]:
    """Backchannel runs inside a longer utterance that stand apart from the other words."""
    clips, i, n = [], 0, len(tokens)
    while i < n:
        if not flags[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and flags[j + 1]:
            j += 1
        if not (i == 0 and j == n - 1):
            head, tail = tokens[i], tokens[j]
            before = i == 0 or (
                head.start is not None
                and tokens[i - 1].end is not None
                and head.start - tokens[i - 1].end >= RUN_GAP_BEFORE_S
            )
            after = j == n - 1 or (
                tail.end is not None
                and tokens[j + 1].start is not None
                and tokens[j + 1].start - tail.end >= RUN_GAP_AFTER_S
            )
            all_scored = all(t.score >= MIN_SCORE for t in tokens[i : j + 1])
            if before and after and all_scored:
                clip = _cut(tokens, i, j, BACKCHANNEL, "bc_cut", cap=False)
                if clip:
                    clips.append(clip)
        i = j + 1
    return clips


def label_utterance(
    text: str,
    words: list[dict],
    lexicon: Lexicon,
    speech_bounds: tuple[float, float] | None = None,
    cut_runs: bool = False,
) -> list[Clip]:
    """Candidate clips of one utterance.

    ``speech_bounds`` (silence-trimmed start and end of the recording) is used for a whole
    backchannel utterance when its words are not aligned well enough. Backchannel runs inside
    longer utterances are cut only with ``cut_runs``: an audit found many of them are answers.
    """
    if "<unintelligible>" in text.lower():
        return []
    tokens = match_times(text, words)
    if not tokens:
        return []
    names = [t.text for t in tokens]
    flags = lexicon.backchannel_flags(names)
    n = len(tokens)
    lead = 0
    while lead < n and flags[lead]:
        lead += 1

    # greetings, invitations and fillers, alone or after backchannel words
    if any(t in lexicon.excluded for t in names) and all(
        f or t in lexicon.excluded for t, f in zip(names, flags, strict=True)
    ):
        return []

    for index in dict.fromkeys((0, lead)):
        # after a backchannel "ना" is a tag question ("ठीक है ना"), not a refusal
        if index >= n:
            continue
        tag = index > 0 and names[index] in lexicon.tag_particles
        if not tag and lexicon.interrupt_at(names, index):
            clip = _cut(tokens, index, n - 1, INTERRUPTION, "int_phrase", cap=True)
            weak = clip and clip.end - clip.start < SHORT_PHRASE_S and clip.score < SHORT_SCORE
            return [] if clip is None or weak else [clip]

    if lead == n:
        clip = _cut(tokens, 0, n - 1, BACKCHANNEL, "bc_utt", cap=False)
        if clip is None and speech_bounds is not None:
            start, end = speech_bounds
            if MIN_CLIP_S <= end - start <= MAX_CLIP_S:
                word = " ".join(names)
                clip = Clip(round(start, 3), round(end, 3), word, BACKCHANNEL, "bc_utt", 0.0)
        return [clip] if clip else []

    clips = _backchannel_runs(tokens, flags) if cut_runs else []
    first = names[0]
    ordinary = (
        n >= 2
        and not flags[0]
        and first not in lexicon.excluded
        and first not in lexicon.particles
    )
    if ordinary:
        clip = _cut(tokens, 0, n - 1, INTERRUPTION, "proxy_onset", cap=True)
        if clip:
            clips.append(clip)
    return clips
