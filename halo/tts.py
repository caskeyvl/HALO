"""Piper TTS: voice + effect chosen in .env (TTS_VOICE, TTS_VOICE_URL, TTS_EFFECT)."""
import subprocess
import time
import wave
from pathlib import Path

from . import config

VOICES = config.ROOT / "voices"
ALIASES = {"glados": "glados-medium"}

EFFECTS = {
    "none": None,
    "robot": ("asetrate=22050*1.05,aresample=22050,atempo=0.95,"
              "chorus=0.7:0.9:20|35:0.35|0.3:0.25|0.4:2|1.5,"
              "aphaser=type=t:speed=0.4:decay=0.25,aecho=0.8:0.6:15:0.25,"
              # the filters above each cut the gain (~15 dB total); renormalize to Piper's loudness
              "loudnorm=I=-14:TP=-1:LRA=11"),
}


def default_voice():
    """Voice name from .env: TTS_VOICE_URL's filename if set, else TTS_VOICE."""
    url = config.get("TTS_VOICE_URL")
    if url:
        return Path(url).name.removesuffix(".onnx")
    name = config.get("TTS_VOICE", "en_US-lessac-medium")
    return ALIASES.get(name, name)


def find_voice(name=None):
    """Exact or partial voice name → path to its .onnx in voices/."""
    name = ALIASES.get(name, name) if name else default_voice()
    exact = VOICES / f"{name}.onnx"
    if exact.exists():
        return exact
    hits = sorted(p for p in VOICES.glob("*.onnx") if name in p.stem)
    if not hits:
        have = ", ".join(p.stem for p in sorted(VOICES.glob("*.onnx"))) or "none"
        raise FileNotFoundError(f"no voice matching '{name}' in voices/ (have: {have}). Run scripts/get_voices.sh")
    return hits[0]


def list_voices():
    return sorted(VOICES.glob("*.onnx"))


class Speaker:
    def __init__(self, voice=None, effect=None):
        from piper import PiperVoice  # lives in .venv
        self.path = find_voice(voice)
        self.voice = PiperVoice.load(str(self.path))
        self.effect = effect or config.get("TTS_EFFECT", "none")
        if self.effect not in EFFECTS:
            raise ValueError(f"TTS_EFFECT must be one of {list(EFFECTS)}, got '{self.effect}'")

    def synth(self, text, out_wav, effect=None):
        """Write text to out_wav (with the effect applied). Returns the path."""
        effect = effect or self.effect
        out_wav = Path(out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        raw = out_wav if EFFECTS[effect] is None else out_wav.with_suffix(".raw.wav")
        with wave.open(str(raw), "wb") as wf:
            self.voice.synthesize_wav(text, wf)
        if EFFECTS[effect]:
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw),
                            "-af", EFFECTS[effect], "-ar", "22050", str(out_wav)], check=True)
            raw.unlink()
        return out_wav


def ensure_bt():
    """If AUDIO_BT_MAC is set and that speaker isn't connected, reconnect it (it must be paired + trusted once)."""
    mac = config.get("AUDIO_BT_MAC")
    if not mac:
        return
    try:
        info = subprocess.run(["bluetoothctl", "info", mac], capture_output=True, text=True, timeout=5).stdout
        if "Connected: yes" not in info:
            subprocess.run(["bluetoothctl", "--timeout", "8", "connect", mac], capture_output=True, timeout=12)
            time.sleep(1.5)  # PipeWire needs a moment to create the sink and make it the default
    except (OSError, subprocess.TimeoutExpired):
        pass  # no bluetoothctl or speaker off: fall back to whatever output exists


def play(wav):
    """Play on the Pi's default PipeWire output (the Bluetooth speaker when connected, else HDMI/headphones)."""
    ensure_bt()
    subprocess.run(["pw-play", str(wav)], check=False)
