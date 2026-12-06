# BargeSense

Backchannel vs interruption detection for Hindi and Hinglish phone calls.

When a caller makes a sound while a voice agent is talking, the agent has to decide whether to stop.
Backchannels such as "haan", "hmm" and "accha" mean "keep going"; interruptions such as "nahi, ruko"
mean "stop". BargeSense is a small CNN on log-mel features that makes this decision from the audio,
on 8 kHz telephone-quality speech.

Work in progress.
