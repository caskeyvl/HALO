# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["faster-whisper>=1.1", "numpy", "nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*"]
# ///
"""HALO speech-to-text server: faster-whisper on an NVIDIA GPU, for a machine on your network (not the Pi).

The Pi POSTs raw 16 kHz mono int16 PCM to /transcribe and gets back {"text": ..., "ms": ...}. Set STT_URL in the Pi's
.env to use it; if this server is down, the Pi transcribes on its own CPU instead.

Run it with uv, which installs Python 3.12, faster-whisper and the CUDA libraries into a cache on first run:

    uv run stt_server.py                                   # small.en on GPU 0, port 8770
    STT_MODEL=medium.en uv run stt_server.py               # bigger = more accurate, still fast on a GPU
    CUDA_VISIBLE_DEVICES=GPU-<uuid> uv run stt_server.py   # pick the GPU (UUIDs: nvidia-smi -L)

Env: STT_MODEL (default small.en), STT_PORT (8770), STT_COMPUTE (float16; int8_float16 to save VRAM), STT_DEVICE
(cuda, or cpu).
"""
import importlib.util
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote


def _ensure_cuda_libs():
    """ctranslate2 finds cuBLAS/cuDNN via LD_LIBRARY_PATH; point it at the pip-installed copies, then re-exec once."""
    dirs = []
    for pkg in ("nvidia.cublas", "nvidia.cudnn"):
        try:
            spec = importlib.util.find_spec(pkg)
        except ModuleNotFoundError:
            spec = None
        if spec and spec.submodule_search_locations:
            dirs.append(os.path.join(list(spec.submodule_search_locations)[0], "lib"))
    current = os.environ.get("LD_LIBRARY_PATH", "")
    missing = [d for d in dirs if d not in current.split(":")]
    if missing and not os.environ.get("_HALO_STT_REEXEC"):
        os.environ["LD_LIBRARY_PATH"] = ":".join(missing + ([current] if current else []))
        os.environ["_HALO_STT_REEXEC"] = "1"
        os.execv(sys.executable, [sys.executable] + sys.argv)


_ensure_cuda_libs()

import numpy as np  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

MODEL = os.environ.get("STT_MODEL", "small.en")
PORT = int(os.environ.get("STT_PORT", 8770))
DEVICE = os.environ.get("STT_DEVICE", "cuda")
COMPUTE = os.environ.get("STT_COMPUTE", "float16" if DEVICE == "cuda" else "int8")

print(f"loading {MODEL} on {DEVICE} ({COMPUTE})...", flush=True)
model = WhisperModel(MODEL, device=DEVICE, compute_type=COMPUTE)
lock = threading.Lock()  # one transcription at a time; the GPU is fast enough that queuing is fine


def transcribe(pcm16, prompt):
    audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    if peak > 0:
        audio = audio * min(0.9 / peak, 30.0)  # the MEMS mic is quiet at a distance
    with lock:
        segments, _ = model.transcribe(audio, language="en", beam_size=5, vad_filter=True,
                                       vad_parameters={"threshold": 0.3}, condition_on_previous_text=False,
                                       initial_prompt=prompt or None)
        return " ".join(s.text.strip() for s in segments).strip()


t = time.perf_counter()
transcribe(np.zeros(16000, np.int16).tobytes(), None)  # warm up CUDA kernels so the first real request is fast
print(f"warm in {time.perf_counter() - t:.1f}s", flush=True)


class Handler(BaseHTTPRequestHandler):
    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._json(200, {"ok": True, "model": MODEL, "device": DEVICE})

    def do_POST(self):
        if self.path.rstrip("/") != "/transcribe":
            return self._json(404, {"error": "POST raw 16 kHz int16 PCM to /transcribe"})
        pcm = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
        t = time.perf_counter()
        try:
            text = transcribe(pcm, unquote(self.headers.get("X-Prompt", "")))
        except Exception as e:  # report, don't die: the Pi falls back to its CPU
            return self._json(500, {"error": f"{type(e).__name__}: {e}"})
        ms = (time.perf_counter() - t) * 1000
        print(f"{len(pcm) / 32000:.1f}s audio → {ms:.0f} ms: {text!r}", flush=True)
        self._json(200, {"text": text, "ms": ms})

    def log_message(self, *a):
        pass


print(f"HALO STT server on :{PORT} ({MODEL})", flush=True)
ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
