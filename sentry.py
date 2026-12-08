"""HALO sentry: camera + face ID + knocks → decide → LLM lines → speak + phone alert.

    .venv/bin/python sentry.py                 # window on the Pi's monitor
    .venv/bin/python sentry.py --no-window     # headless
    .venv/bin/python sentry.py --no-speak      # don't play audio (still writes logs/last_speech.wav)

Knocks (until the ESP32 knock node exists):  press k in the window, or
    curl -X POST http://<pi>:8765/knock

Events (see halo/llm.py):
    stranger        unknown face in view for STRANGER_SECONDS, owner not in view  → alert + speak
    knock_stranger  knock while an unknown face is in view                          → alert + speak
    knock_unseen    knock, nobody in view                                           → alert + speak
    owner_home      owner's face in view for OWNER_SECONDS                          → greet (alert only if ALERT_ON_OWNER)
    conversation    someone talks to the knock node's mic (VOICE_ENABLED)                → transcribe, reply out loud
                    (texts the owner what they said unless the owner is the one talking)
Every event is logged to logs/events.csv with per-stage latency.
"""
import argparse
import csv
import queue
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from halo import alerts, config, enrolled_path, get_engine, llm, stt, tts
from halo.camera import open_camera

ap = argparse.ArgumentParser()
ap.add_argument("--no-window", action="store_true")
ap.add_argument("--no-speak", action="store_true")
ap.add_argument("--thresh", type=float, default=config.get_float("FACE_MATCH_THRESHOLD", 0.45))
args = ap.parse_args()

STRANGER_SECONDS = config.get_float("SENTRY_STRANGER_SECONDS", 2.0)
OWNER_SECONDS = config.get_float("SENTRY_OWNER_SECONDS", 1.0)
SEEN_WINDOW = config.get_float("SENTRY_SEEN_WINDOW", 3.0)          # "in view" = seen within this many seconds
ALERT_COOLDOWN = config.get_float("SENTRY_ALERT_COOLDOWN", 60)     # min seconds between stranger/knock alerts
GREET_COOLDOWN = config.get_float("SENTRY_GREET_COOLDOWN", 600)
ALERT_ON_OWNER = config.get_bool("SENTRY_ALERT_ON_OWNER", False)
# After you're recognized, an "unknown" face in the next few seconds is almost always you at a bad angle, not a
# stranger. No stranger alerts until you've been out of view this long. (Trade-off: someone right behind you.)
OWNER_GRACE = config.get_float("SENTRY_OWNER_GRACE", 30)
KNOCK_PORT = int(config.get("KNOCK_PORT", 8765))
VOICE_ENABLED = config.get_bool("VOICE_ENABLED", False)
SPEECH_PORT = int(config.get("SPEECH_PORT", 8766))
ECHO_GUARD = config.get_float("VOICE_ECHO_GUARD", 1.0)  # ignore the mic this long after HALO stops talking
# Self-collection: save a crop when you're matched with high confidence, so the enrollment picks up new lighting,
# angles and clothes over time. Crops land in data/me/auto_*.jpg; run scripts/retrain.sh to re-enroll with them.
AUTOCOLLECT = config.get_bool("SENTRY_AUTOCOLLECT", True)
AUTOCOLLECT_SIM = config.get_float("SENTRY_AUTOCOLLECT_SIM", 0.6)      # well above the match threshold: no strangers
AUTOCOLLECT_EVERY = config.get_float("SENTRY_AUTOCOLLECT_EVERY", 20)   # seconds between saved crops
AUTOCOLLECT_MAX = int(config.get("SENTRY_AUTOCOLLECT_MAX", 500))
LOG = Path("logs/events.csv")
CLIPS = Path("data/knock_clips")


# ── who's in view ────────────────────────────────────────────────────────────────
class Presence:
    """Per label: when the current continuous sighting started, and when it was last seen."""
    GAP = 1.0  # a sighting survives dropouts shorter than this (missed detections, head turns)

    def __init__(self):
        self.start, self.last = {}, {}

    def saw(self, label, now):
        if now - self.last.get(label, -1e9) > self.GAP:
            self.start[label] = now
        self.last[label] = now

    def streak(self, label, now):
        return now - self.start[label] if now - self.last.get(label, -1e9) <= self.GAP else 0.0

    def recent(self, label, now, window=SEEN_WINDOW):
        return now - self.last.get(label, -1e9) <= window


# ── knocks: HTTP endpoint (the ESP32 will POST here) + k key ─────────────────────
knocks = queue.Queue()


class KnockHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        path = self.path.rstrip("/")
        body = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
        if path == "/knock":
            if speaking.is_set() or time.time() < spoke_until + ECHO_GUARD:
                print("→ knock ignored (HALO was talking; the mic hears the speaker)")
            else:
                knocks.put(time.time())
            self.send_response(204)
        elif path == "/clip":  # knock node uploads a WAV around each knock → knock dataset
            CLIPS.mkdir(parents=True, exist_ok=True)
            (CLIPS / time.strftime("knock_%Y%m%d_%H%M%S.wav")).write_bytes(body)
            self.send_response(204)
        else:
            self.send_response(404)
        self.end_headers()

    def log_message(self, *a):
        pass


threading.Thread(target=ThreadingHTTPServer(("0.0.0.0", KNOCK_PORT), KnockHandler).serve_forever, daemon=True).start()

# ── speech: the knock node streams "HALO" + raw 16 kHz int16 PCM over TCP while someone talks ──
utterances = queue.Queue()
# Echo guard: the mic hears the speaker. HALO's speech runs from speak_start to spoke_until (+ ECHO_GUARD for room echo
# and Bluetooth delay); any utterance that overlaps that window is HALO hearing itself.
speak_start = spoke_until = 0.0
speaking = threading.Event()


class SpeechHandler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(12)
        started = time.time() - 0.5  # the node sends 0.5 s of pre-roll
        chunks = []
        try:
            if self.request.recv(4) != b"HALO":
                return
            while chunk := self.request.recv(4096):
                chunks.append(chunk)
        except OSError:
            pass
        pcm = b"".join(chunks)
        secs = len(pcm) / 32000
        halo_until = float("inf") if speaking.is_set() else spoke_until + ECHO_GUARD
        if started < halo_until and time.time() > speak_start:
            print(f"→ speech ignored ({secs:.1f} s; overlapped HALO talking)")
        elif secs >= 0.5:
            utterances.put(pcm)  # if HALO is still thinking about something else, this waits its turn


if VOICE_ENABLED:
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    threading.Thread(target=socketserver.ThreadingTCPServer(("0.0.0.0", SPEECH_PORT), SpeechHandler).serve_forever,
                     daemon=True).start()


# ── actions: LLM → speak + alert, on a worker thread ─────────────────────────────
jobs = queue.Queue()
busy = threading.Event()


def log_event(row):
    LOG.parent.mkdir(exist_ok=True)
    if LOG.exists() and LOG.open().readline().strip() != ",".join(row):
        LOG.rename(LOG.with_name(f"events_{int(time.time())}.csv"))  # columns changed: start a new file
    new = not LOG.exists()
    with LOG.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


conversation = []  # recent (heard, replied) pairs, so follow-ups make sense


def save_utterance(pcm):
    """Keep what the mic heard (logs/utterances/*.wav) for debugging transcription."""
    import wave
    d = Path("logs/utterances")
    d.mkdir(parents=True, exist_ok=True)
    with wave.open(str(d / time.strftime("utt_%H%M%S.wav")), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm)


def handle(speaker, event, raw_jpeg, boxed_jpeg, t_event, extra):
    global speak_start, spoke_until
    heard, stt_ms = "", 0.0
    if event == "conversation":
        t = time.perf_counter()
        pcm = extra.pop("audio")
        save_utterance(pcm)
        heard = stt.transcribe(pcm)
        stt_ms = (time.perf_counter() - t) * 1000
        print(f"\n[heard] \"{heard}\" ({stt_ms:.0f} ms, {extra['who']})")
        if len(heard) < 2:
            return
        while conversation and time.time() - conversation[0][0] > 180:
            conversation.pop(0)
        extra.update(heard=heard, history=[(h, r) for _, h, r in conversation[-3:]])
    lines, info = llm.compose(event, raw_jpeg, **extra)
    t_llm = time.perf_counter()
    if event == "conversation":
        conversation.append((time.time(), heard, lines["speech"]))

    sent = {"ok": False, "ms": 0.0, "err": "skipped"}
    tg = None
    owner_event = event == "owner_home" or extra.get("who") == "the owner"
    if not owner_event or ALERT_ON_OWNER:
        def send():
            sent["ok"], sent["ms"], sent["err"] = alerts.send(f"HALO: {lines['alert']}", boxed_jpeg)
        tg = threading.Thread(target=send)
        tg.start()

    wav = speaker.synth(lines["speech"], "logs/last_speech.wav")
    t_tts = time.perf_counter()
    if not args.no_speak:
        speak_start = time.time()
        speaking.set()
        try:
            tts.play(wav)
        finally:
            speaking.clear()
    spoke_until = time.time()
    if tg:
        tg.join()

    print(f"\n[{event}] via {info['source']} ({info['ms']:.0f} ms){'  ⚠ ' + info['error'] if info['error'] else ''}")
    print(f"  says:  {lines['speech']}")
    print(f"  phone: {lines['alert']}  [{'sent' if sent['ok'] else sent['err']}]")
    print(f"  event→audio {1000 * (t_tts - t_event):.0f} ms (llm {info['ms']:.0f} + tts {1000 * (t_tts - t_llm):.0f})")
    log_event({
        "t": f"{time.time():.3f}", "event": event, "llm_source": info["source"], "llm_ms": f"{info['ms']:.0f}",
        "llm_error": info["error"], "stt_ms": f"{stt_ms:.0f}", "heard": heard, "tts_ms": f"{1000 * (t_tts - t_llm):.0f}",
        "event_to_audio_ms": f"{1000 * (t_tts - t_event):.0f}", "telegram_ok": sent["ok"],
        "telegram_ms": f"{sent['ms']:.0f}", "speech": lines["speech"], "alert": lines["alert"],
    })


def worker():
    speaker = tts.Speaker()
    if VOICE_ENABLED:
        stt.load()  # first run downloads the Whisper model
    while True:
        job = jobs.get()
        busy.set()
        try:
            handle(speaker, *job)
        except Exception as e:  # keep the sentry alive; one failed event shouldn't stop the next
            print(f"\n⚠ {job[0]} failed: {type(e).__name__}: {e}")
        finally:
            busy.clear()


threading.Thread(target=worker, daemon=True).start()


# ── main loop: see, decide ───────────────────────────────────────────────────────
try:
    me = np.load(enrolled_path())["mean"]
except FileNotFoundError:
    me = None
    print(f"⚠ no enrollment at {enrolled_path()}: everyone is UNKNOWN. Run collect.py + enroll.py to fix.")

eng = get_engine(gray=True)
cam = open_camera()
seen = Presence()
last_fired = {}
print(f"HALO sentry running. LLM: {config.get('LLM_PROVIDER', 'none')} · Telegram: "
      f"{'on' if alerts.enabled() else 'off'} · knock: POST :{KNOCK_PORT}/knock or k"
      f"{f' · voice: TCP :{SPEECH_PORT}' if VOICE_ENABLED else ''}")


def cooled(event, cooldown, now):
    return now - last_fired.get(event, -1e9) >= cooldown


def fire(event, frame, boxed, now, **extra):
    last_fired[event] = now
    if event.startswith("knock") or event == "stranger":  # one stranger alert per cooldown, whatever triggered it
        last_fired["stranger"] = last_fired["knock"] = now
    jpg = lambda im: cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
    jobs.put((event, jpg(frame), jpg(boxed), time.perf_counter(), extra))
    print(f"→ {event}")


Path("data/me").mkdir(parents=True, exist_ok=True)
last_auto = last_facelog = 0.0
Path("logs").mkdir(exist_ok=True)
new_facelog = not Path("logs/faces.csv").exists()
facelog = open("logs/faces.csv", "a")
if new_facelog:
    facelog.write("t,n_faces,sims,widths_px\n")
auto_count = len(list(Path("data/me").glob("auto_*.jpg")))
try:
    while True:
        frame = cam.capture_array()
        now = time.time()
        faces = eng.detect(frame)
        crops = [eng.align(frame, f) for f in faces]
        sims = [float(e @ me) for e in eng.embed_crops(crops)] if (me is not None and crops) else [0.0] * len(faces)

        if len(faces) and now - last_facelog >= 0.5:  # match scores, 2/s: shows how close to the threshold you are
            facelog.write(f"{now:.2f},{len(faces)},{';'.join(f'{x:.3f}' for x in sims)},"
                          f"{';'.join(str(int(f[2])) for f in faces)}\n")
            facelog.flush()
            last_facelog = now

        if (AUTOCOLLECT and len(faces) == 1 and sims[0] >= AUTOCOLLECT_SIM and now - last_auto >= AUTOCOLLECT_EVERY
                and auto_count < AUTOCOLLECT_MAX):
            cv2.imwrite(f"data/me/auto_{time.strftime('%Y%m%d_%H%M%S')}.jpg", crops[0])
            last_auto, auto_count = now, auto_count + 1

        boxed = frame.copy()
        for f, sim in zip(faces, sims):
            label = "me" if sim >= args.thresh else "unknown"
            seen.saw(label, now)
            x, y, w, h = f[:4].astype(int)
            color = (0, 255, 0) if label == "me" else (0, 0, 255)
            cv2.rectangle(boxed, (x, y), (x + w, y + h), color, 2)
            cv2.putText(boxed, f"{'ME' if label == 'me' else 'UNKNOWN'} {sim:.2f}", (x, max(30, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        owner_here = seen.recent("me", now)
        while not utterances.empty():
            who = ("the owner" if owner_here else "an unrecognized person" if seen.recent("unknown", now)
                   else "nobody: no face is visible")
            fire("conversation", frame, boxed, now, audio=utterances.get(), who=who)
        while not knocks.empty():
            knocks.get()
            if owner_here:
                print("→ knock ignored (owner in view)")
            elif cooled("knock", 10, now):
                fire("knock_stranger" if seen.recent("unknown", now) else "knock_unseen", frame, boxed, now)
        if seen.streak("me", now) >= OWNER_SECONDS and cooled("owner_home", GREET_COOLDOWN, now):
            fire("owner_home", frame, boxed, now)
        elif (seen.streak("unknown", now) >= STRANGER_SECONDS and not seen.recent("me", now, OWNER_GRACE)
              and cooled("stranger", ALERT_COOLDOWN, now)):
            fire("stranger", frame, boxed, now)

        if not args.no_window:
            status = (f"me {seen.streak('me', now):.1f}s  unknown {seen.streak('unknown', now):.1f}s"
                      f"{'  | thinking...' if busy.is_set() else ''}")
            cv2.putText(boxed, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
            cv2.imshow("HALO sentry", boxed)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("k"):
                knocks.put(now)
except KeyboardInterrupt:
    pass
finally:
    cam.stop()
    cam.close()
    eng.close()
    cv2.destroyAllWindows()
