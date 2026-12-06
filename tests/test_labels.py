import pytest

from bargesense.data.label import Lexicon, label_utterance, normalise_token

LEXICON = Lexicon.load()


def words(text, gap=0.0, score=0.9):
    return [
        {"word": w, "start": 0.1 + i * (0.3 + gap), "end": 0.4 + i * (0.3 + gap), "score": score}
        for i, w in enumerate(text.split())
    ]


def labelled(text, **kw):
    return [
        (c.label, c.source_rule)
        for c in label_utterance(text, words(text, **kw), LEXICON, cut_runs=True)
    ]


def test_spelling_variants_match():
    assert normalise_token("हाँ,") == normalise_token("हां")
    assert normalise_token("Uh-huh!") == "uhhuh"


@pytest.mark.parametrize("text", ["हाँ हाँ", "ठीक है", "haan ji", "okay"])
def test_backchannel_utterances(text):
    assert labelled(text) == [("backchannel", "bc_utt")]


@pytest.mark.parametrize("text", ["नहीं रुको", "हाँ लेकिन सुनो", "ek minute", "achha wait", "ना"])
def test_interrupt_wins_even_after_backchannel_words(text):
    assert labelled(text) == [("interruption", "int_phrase")]


@pytest.mark.parametrize("text", ["हेलो", "हाँ बोलिए", "है", "haan <unintelligible>", "तो"])
def test_excluded(text):
    assert labelled(text) == []


def test_ordinary_speech_is_a_secondary_positive():
    assert labelled("मेरा नाम राम") == [("interruption", "proxy_onset")]
    assert labelled("हाँ मेरा नाम") == []


def test_backchannel_run_needs_silence_around_it():
    assert labelled("हाँ मेरा नाम", gap=0.4) == [("backchannel", "bc_cut")]


def test_interrupt_clip_starts_at_the_phrase_and_is_capped():
    text = "हाँ लेकिन मैं कल आया था और फिर चला गया"
    (clip,) = label_utterance(text, words(text), LEXICON)
    assert clip.start == pytest.approx(0.4) and clip.end - clip.start == pytest.approx(1.5)


def test_badly_aligned_words_fall_back_to_trimmed_bounds_for_backchannels_only():
    poor = words("हाँ", score=0.1)
    assert label_utterance("हाँ", poor, LEXICON) == []
    (clip,) = label_utterance("हाँ", poor, LEXICON, speech_bounds=(0.2, 0.6))
    assert (clip.start, clip.end) == (0.2, 0.6)


def test_tag_question_and_new_are_not_interruptions():
    assert labelled("ठीक है ना आप बताइए") == []
    assert labelled("नई गाड़ी खरीदी") == [("interruption", "proxy_onset")]


def test_backchannel_runs_are_off_by_default():
    text = "हाँ मेरा नाम"
    assert label_utterance(text, words(text, gap=0.4), LEXICON) == []


def test_language_tag():
    from bargesense.data.label import utterance_lang

    loan = LEXICON.loanwords
    assert loan
    assert utterance_lang("acc-hinglish", "हाँ", loan) == "hinglish"
    assert utterance_lang("indicvoices", "नहीं मैं जा रहा हूँ", loan) == "hindi"
    assert utterance_lang("indicvoices", "ठीक है okay", loan) == "hinglish"
    assert utterance_lang("indicvoices", "मेरा टाइम खराब", loan) == "hinglish"
    assert utterance_lang("indicvoices", "हाँ <unintelligible> A", loan) == "hindi"


def test_new_loanword_phrases():
    assert labelled("वेट एक मिनट")[0][0] == "interruption"
    assert labelled("येस") == [("backchannel", "bc_utt")]
