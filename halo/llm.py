"""Writes HALO's lines for an event: what to say out loud + what to text the owner.

Provider comes from .env (LLM_PROVIDER):
  anthropic  Claude via the official Anthropic SDK (LLM_API_KEY or ANTHROPIC_API_KEY)
  ollama     an Ollama server's native /api/chat (local models; honors LLM_NO_THINKING with images)
  openai     any OpenAI-compatible /chat/completions server: LM Studio, vLLM, OpenRouter, OpenAI
  none       no LLM, fixed fallback lines
If the LLM errors or takes longer than LLM_TIMEOUT seconds, the fixed fallback lines are used.
"""
import base64
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from . import config

# What HALO knows about each event; the LLM turns this into words.
EVENTS = {
    "stranger": "An unrecognized person is standing at the front door. The owner is not home.",
    "knock_stranger": "Someone knocked on the front door, and an unrecognized person is visible at the door.",
    "knock_unseen": "Someone knocked on the front door, but no face is visible to the camera.",
    "owner_home": "The owner just arrived home and was recognized by face.",
    "conversation": "Someone at the front door spoke to you. They said: \"{heard}\". Who the camera sees: {who}.",
}

FALLBACK = {
    "stranger": {"speech": "Hello. You are on camera, and the owner has been notified.",
                 "alert": "Unknown person at the door."},
    "knock_stranger": {"speech": "Hello. You are on camera, and the owner has been notified.",
                       "alert": "Knock at the door from an unknown person."},
    "knock_unseen": {"speech": "Who is there? Step in front of the camera.",
                     "alert": "Someone knocked, but no one is visible on camera."},
    "owner_home": {"speech": "Welcome home.", "alert": "You arrived home."},
    "conversation": {"speech": "Noted. The owner will get your message.",
                     "alert": "Someone at the door said: \"{heard}\""},
}

SCHEMA = {
    "type": "object",
    "properties": {
        "speech": {"type": "string", "description": "Spoken out loud at the door by TTS. One to three short sentences."},
        "alert": {"type": "string", "description": "Text message to the owner's phone. One or two sentences."},
    },
    "required": ["speech", "alert"],
    "additionalProperties": False,
}

TASK = """Event: {event}
Time: {time}

Write two things in your persona (if they asked or said something, respond to it directly):
- "speech": what you say out loud through the door speaker. One to three short sentences, plain words that read well \
aloud (no emoji, no markdown, no lists). Address whoever is at the door{owner_note}.
- "alert": a text to the owner's phone. One or two sentences: what happened{describe}.
Reply with only a JSON object with the keys "speech" and "alert"."""


def _persona():
    path = config.ROOT / config.get("PERSONA_FILE", "prompts/persona.md")
    return path.read_text().strip()


def _prompt(event, extra, has_image):
    is_owner = event == "owner_home" or extra.get("who") == "the owner"
    turns = extra.get("history", [])
    history = ""
    if turns:  # small models copy earlier replies verbatim unless told not to
        history = ("\n\nConversation so far, oldest first:\n"
                   + "".join(f"- They: \"{h}\"\n  You: \"{r}\"\n" for h, r in turns)
                   + "Reply to what they just said, not to the earlier lines. Say something new: do not repeat or "
                     "reuse phrases from your earlier replies, and do not just echo their words back.")
    if is_owner:
        describe = ""
    elif has_image:
        describe = ", plus a brief neutral description of the person in the attached door snapshot, if one is visible"
    else:
        describe = ". No image is attached, so do not describe anyone's appearance"
    return TASK.format(
        event=EVENTS[event].format(**extra) + history,
        time=time.strftime("%A %H:%M"),
        owner_note=" (the owner)" if is_owner else "",
        describe=describe,
    )


def _anthropic(event, jpeg, timeout, extra):
    import anthropic

    client = anthropic.Anthropic(api_key=config.get("LLM_API_KEY"), timeout=timeout, max_retries=0)
    content = []
    if jpeg is not None:
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                     "data": base64.standard_b64encode(jpeg).decode()}})
    content.append({"type": "text", "text": _prompt(event, extra, jpeg is not None)})
    resp = client.beta.messages.create(
        model=config.get("LLM_MODEL", "claude-opus-5-5"),
        max_tokens=2000,
        system=_persona(),
        messages=[{"role": "user", "content": content}],
        output_config={"effort": config.get("LLM_EFFORT", "low"),
                       "format": {"type": "json_schema", "schema": SCHEMA}},
        # If a safety classifier declines (e.g. it reads a deterrent line as a threat), retry on a fallback model.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"refused: {resp.stop_details.category if resp.stop_details else 'unknown'}")
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text)


def _openai(event, jpeg, timeout, extra):
    import requests

    base = config.get("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    send_image = jpeg is not None and config.get_bool("LLM_VISION", True)
    content = [{"type": "text", "text": _prompt(event, extra, send_image)}]
    if send_image:
        content.insert(0, {"type": "image_url",
                           "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}})
    headers = {"Authorization": f"Bearer {config.get('LLM_API_KEY')}"} if config.get("LLM_API_KEY") else {}
    body = {
        "model": config.get("LLM_MODEL"),
        "messages": [{"role": "system", "content": _persona()}, {"role": "user", "content": content}],
        "response_format": {"type": "json_object"},
        "max_tokens": 1500,
    }
    if config.get_bool("LLM_NO_THINKING", False):  # Ollama: skip the reasoning phase for fast replies
        body["reasoning_effort"] = "none"
        body["think"] = False
    r = requests.post(f"{base}/chat/completions", headers=headers, timeout=timeout, json=body)
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"]
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)  # reasoning models (e.g. Qwen) may inline thoughts
    return json.loads(text[text.find("{"): text.rfind("}") + 1])  # tolerate stray text around the JSON


_session = None


def _post(url, timeout, **kw):
    """POST over a kept-alive connection. A stalled connect (flaky WiFi) fails after 1.5 s and is retried once,
    instead of eating the whole timeout."""
    global _session
    import requests

    if _session is None:
        _session = requests.Session()
    t0 = time.perf_counter()
    try:
        return _session.post(url, timeout=(1.5, timeout), **kw)
    except requests.exceptions.ConnectionError:  # includes ConnectTimeout and a dropped kept-alive connection
        left = timeout - (time.perf_counter() - t0)
        if left < 1:
            raise
        return _session.post(url, timeout=(1.5, left), **kw)


def _ollama(event, jpeg, timeout, extra):
    """Ollama's native /api/chat: honors think=false (also with images) and enforces the JSON schema."""

    base = config.get("LLM_BASE_URL", "http://localhost:11434").rstrip("/").removesuffix("/v1")
    send_image = jpeg is not None and config.get_bool("LLM_VISION", True)
    msg = {"role": "user", "content": _prompt(event, extra, send_image)}
    if send_image:
        msg["images"] = [base64.b64encode(jpeg).decode()]
    body = {
        "model": config.get("LLM_MODEL"),
        "messages": [{"role": "system", "content": _persona()}, msg],
        "format": SCHEMA,
        "stream": False,
        "keep_alive": -1,  # keep the model in GPU memory: reloading takes seconds and would blow the timeout
        # repeat_penalty discourages reusing words already in the context (earlier replies), a 9B model's habit
        "options": {"num_predict": 400, "temperature": 0.9, "repeat_penalty": 1.15},
    }
    if config.get_bool("LLM_NO_THINKING", False):
        body["think"] = False
    r = _post(f"{base}/api/chat", timeout, json=body)
    r.raise_for_status()
    text = re.sub(r"<think>.*?</think>", "", r.json()["message"]["content"], flags=re.S)
    return json.loads(text[text.find("{"): text.rfind("}") + 1])


PROVIDERS = {"anthropic": _anthropic, "openai": _openai, "ollama": _ollama}
_pool = ThreadPoolExecutor(max_workers=2)  # a timed-out call finishes in the background and is discarded


def _shrink(jpeg, width=640):
    """Downscale the snapshot: a 1280x720 frame doubles the image tokens (~0.5 s more) for no useful detail."""
    if jpeg is None:
        return None
    import cv2
    import numpy as np

    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape[1] <= width:
        return jpeg
    img = cv2.resize(img, (width, img.shape[0] * width // img.shape[1]), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def compose(event, jpeg=None, **extra):
    """→ (lines: {"speech", "alert"}, info: {"source", "ms", "error"}). Never raises.
    extra: for "conversation", heard=<transcript>, who=<who's in view>, history=[(heard, replied), ...]."""
    provider = config.get("LLM_PROVIDER", "none")
    timeout = config.get_float("LLM_TIMEOUT", 6)
    t = time.perf_counter()
    jpeg = _shrink(jpeg)
    if provider in PROVIDERS:
        try:
            # Hard deadline: an HTTP timeout only bounds each read, so a slow stream could run far past it.
            lines = _pool.submit(PROVIDERS[provider], event, jpeg, timeout, extra).result(timeout=timeout)
            if lines.get("speech") and lines.get("alert"):
                return lines, {"source": provider, "ms": (time.perf_counter() - t) * 1000, "error": ""}
            err = "missing fields"
        except FutureTimeout:
            err = f"timed out after {timeout:g} s"
        except Exception as e:  # any failure → fallback; HALO must still act
            err = f"{type(e).__name__}: {e}"[:200]
    else:
        err = "" if provider == "none" else f"unknown LLM_PROVIDER '{provider}'"
    lines = {k: v.format(**extra) for k, v in FALLBACK[event].items()}
    return lines, {"source": "fallback", "ms": (time.perf_counter() - t) * 1000, "error": err}
