"""Speech-to-text. Uses the GPU server (server/stt_server.py) if STT_URL is set, else faster-whisper on the Pi CPU.

If the server is down or slow (STT_URL_TIMEOUT), it falls back to the Pi CPU, so talk-back keeps working.
"""
from urllib.parse import quote

import numpy as np

from . import config

_model = None
# Biases Whisper toward what people actually say at a front door.
DEFAULT_PROMPT = "A visitor talking to HALO, a home security AI, at an apartment front door."
last = {"where": "", "error": ""}  # where the last transcription ran (for logs)


def load():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel  # lives in .venv; downloads the model on first use
        _model = WhisperModel(config.get("STT_MODEL", "base.en"), device="cpu", compute_type="int8",
                              cpu_threads=int(config.get("STT_THREADS", 4)))
    return _model


def _remote(pcm16, url, prompt):
    from .llm import _post  # same kept-alive connection + fast connect retry

    r = _post(url.rstrip("/") + "/transcribe", config.get_float("STT_URL_TIMEOUT", 4), data=pcm16,
              headers={"Content-Type": "application/octet-stream", "X-Prompt": quote(prompt)})
    r.raise_for_status()
    return r.json()["text"]


def _local(pcm16, prompt):
    audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    if peak > 0:
        audio = audio * min(0.9 / peak, 30.0)  # normalize: the MEMS mic is quiet at a distance
    segments, _ = load().transcribe(audio, language="en", beam_size=1, vad_filter=True,
                                    vad_parameters={"threshold": 0.3}, condition_on_previous_text=False,
                                    initial_prompt=prompt)
    return " ".join(s.text.strip() for s in segments).strip()


def transcribe(pcm16: bytes) -> str:
    """Raw 16 kHz mono int16 PCM → text ('' if nothing intelligible)."""
    prompt = config.get("STT_PROMPT", DEFAULT_PROMPT)
    url = config.get("STT_URL")
    if url:
        try:
            text = _remote(pcm16, url, prompt)
            last.update(where="server", error="")
            return text
        except Exception as e:  # server down/slow → Pi CPU
            last.update(error=f"{type(e).__name__}: {e}"[:200])
            print(f"STT server failed ({last['error']}), using the Pi CPU", flush=True)
    last["where"] = "pi"
    return _local(pcm16, prompt)
