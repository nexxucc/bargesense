"""Gradio demo: should the voice agent stop talking for this caller sound?"""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf
from onnx_core import Engine

HERE = Path(__file__).resolve().parent
engine = Engine(HERE / "model" if (HERE / "model").is_dir() else HERE.parent / "site" / "model")
engine.analyse(np.zeros(8000, dtype=np.float32), 8000)  # warm up

MAX_SECONDS = 30.0
SHORT_SECONDS = 0.2
HEADERS = ["System", "Decision", "Agent", "p(interrupt)", "Audio needed (ms)", "Compute (ms)"]




def read_audio(path: str) -> tuple[np.ndarray, int]:
    """Read a file for scoring, raising ``gr.Error`` with a readable reason."""
    try:
        info = sf.info(path)
        if info.duration > MAX_SECONDS:
            raise gr.Error(
                f"The clip is {info.duration:.0f} s long. Please use at most {MAX_SECONDS:.0f} s."
            )
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError, OSError) as exc:
        raise gr.Error("Could not read this file. Please use WAV, FLAC or OGG.") from exc
    if audio.shape[0] == 0:
        raise gr.Error("The recording is empty.")
    return audio.mean(axis=1), sr


def row(system: str, result: dict) -> list:
    label = result["label"]
    action = "stops" if label == "interruption" else "keeps talking"
    return [
        system,
        label.replace("_", " "),
        action,
        f"{result['p_interrupt']:.2f}",
        result["window_ms"],
        f"{result['ms']:.1f}",
    ]


def analyse(path: str | None, min_speech_ms: float):
    if not path:
        raise gr.Error("Upload a file, record from the microphone or pick a sample first.")
    audio, sr = read_audio(path)
    min_speech_ms = int(min_speech_ms)
    res = engine.analyse(audio, sr, min_speech_ms)
    ours = res["bargesense"]
    rows = [
        row("BargeSense", ours),
        row("Silero VAD", res["silero"]),
        row(f"Silero VAD + {min_speech_ms} ms minimum", res["silero_min"]),
    ]
    if ours["label"] == "no_speech":
        summary = "### No speech detected: the agent keeps talking."
    elif ours["label"] == "interruption":
        summary = "### Interruption: the agent should stop."
    else:
        summary = "### Backchannel: the agent should keep talking."
    if audio.size / sr < SHORT_SECONDS:
        summary += "\n\nThe clip is very short; it was padded with silence."
    return summary, rows


def build_demo() -> gr.Blocks:
    samples = sorted(str(p) for p in (HERE / "samples").glob("*.wav"))
    with gr.Blocks(title="BargeSense") as demo:
        gr.Markdown(
            "# BargeSense\n"
            "A caller makes a sound while a voice agent is talking. Is it a backchannel "
            "(*haan, hmm, accha*) or an interruption (*nahi, ruko*)? Give the caller's audio "
            "only, up to 30 s. The first request after a restart can be slow."
        )
        audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Caller audio")
        min_ms = gr.Slider(
            100, 1500, value=500, step=50, label="Minimum speech duration for the third system (ms)"
        )
        button = gr.Button("Decide", variant="primary")
        summary = gr.Markdown()
        table = gr.Dataframe(headers=HEADERS, interactive=False, wrap=True)
        button.click(analyse, [audio, min_ms], [summary, table], api_name="analyse")
        if samples:
            gr.Examples(samples, inputs=audio, label="Samples")
    return demo


if __name__ == "__main__":
    build_demo().queue(max_size=20).launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "8080")), max_file_size="10mb")
