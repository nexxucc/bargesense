import pandas as pd

from bargesense.data import clips


def table(n_speakers=40, per_speaker=6):
    rows = []
    for s in range(n_speakers):
        for i in range(per_speaker):
            positive = i % 2 == 0
            rows.append(
                {
                    "clip_id": f"c{s}-{i}",
                    "src": "a" if s % 2 else "b",
                    "speaker": f"s{s}",
                    "audio": "x.wav",
                    "start": 0.0,
                    "end": 0.5,
                    "word": "w",
                    "label": "interruption" if positive else "backchannel",
                    "source_rule": "proxy_onset" if positive else "bc_utt",
                    "score": 1.0,
                    "transcript": "w",
                    "lang": "hindi",
                }
            )
    return pd.DataFrame(rows)


def test_speakers_never_cross_splits_and_proxies_are_capped():
    out = clips.build(table())
    assert out.groupby("speaker").split.nunique().max() == 1
    assert set(out.split) == {"train", "val", "test"}
    for _, part in out.groupby(["src", "split"]):
        assert (part.source_rule == "proxy_onset").sum() <= (part.label == "backchannel").sum()


def test_one_speaker_cannot_dominate_a_class():
    heavy = table()
    heavy.loc[heavy.index[:120], "speaker"] = "s0"
    out = clips.cap_speakers(heavy)
    share = out[out.speaker == "s0"].groupby("label").size() / out.groupby("label").size()
    assert share.max() < 0.1
