"""Synthesize a line with one or more Piper voices (runs on the Pi). Defaults come from .env.

    .venv/bin/python say.py "Hello there"                          # TTS_VOICE + TTS_EFFECT from .env
    .venv/bin/python say.py "Hello there" -v glados amy jenny      # compare several voices
    .venv/bin/python say.py "Hello there" -v all --robot           # every voice, plain + robot versions
    .venv/bin/python say.py "Hello there" --play                   # also play it on the Pi's speaker

Voice names can be partial: "amy" matches voices/en_US-amy-medium.onnx. Writes clips to out/.
"""
import argparse
import time
from pathlib import Path

from halo import tts

ap = argparse.ArgumentParser()
ap.add_argument("text")
ap.add_argument("-v", "--voices", nargs="+", default=[None], help="default: TTS_VOICE in .env; 'all' = every voice")
ap.add_argument("--robot", action="store_true", help="write a plain and a robot-FX version of each")
ap.add_argument("--play", action="store_true", help="play on the Pi's default audio output")
ap.add_argument("--out", default="out")
args = ap.parse_args()

paths = tts.list_voices() if args.voices == ["all"] else [tts.find_voice(v) for v in args.voices]
out = Path(args.out)
out.mkdir(exist_ok=True)
for old in out.glob("*.wav"):
    old.unlink()

for i, path in enumerate(paths, 1):
    spk = tts.Speaker(path.stem)
    effects = ["none", "robot"] if args.robot else [spk.effect]
    for fx in effects:
        wav = out / f"{i:02d}_{path.stem}{'' if fx == 'none' else '_' + fx}.wav"
        t = time.perf_counter()
        spk.synth(args.text, wav, effect=fx)
        print(f"{wav.name:45s} {time.perf_counter() - t:.2f}s")
        if args.play:
            tts.play(wav)
