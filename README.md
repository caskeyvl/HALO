# HALO — Home Awareness & Local Observation

An edge-AI guard for an apartment front door. A Raspberry Pi 5 with a Hailo-8 accelerator watches the door camera and
recognizes **me vs. anyone else**. An ESP32 with a microphone by the door hears knocks and streams visitors' speech.
HALO decides what's happening, has an LLM write a line in its (dry, sarcastic) persona, says it out loud with Piper
TTS, and can text my phone. Visitors can talk back and hold a short conversation.

Final project for Embedded AI (CU Boulder).

> **Status:** everything below runs end to end on the hardware: face ID on the Hailo-8, the ESP32 knock and voice
> node, the sentry logic, LLM-written replies (local Qwen 3.5 9B via Ollama, or Claude), Whisper speech-to-text
> (on a GPU server or the Pi CPU), Piper TTS over a Bluetooth speaker, and optional Telegram alerts.

---

## Hardware

| Part | Notes |
|---|---|
| Raspberry Pi 5 (16 GB) | 8 GB should also work. |
| Raspberry Pi AI HAT+ with **Hailo-8** (26 TOPS) | The Hailo-8L (13 TOPS) should work with HEFs compiled for `hailo8l` (not tested). |
| Pi Camera Module 2 **NoIR** (IMX219) | No IR-cut filter, so daytime colors look pink; that's expected. Pi 5 needs the 22→15-pin CSI cable. |
| Monitor (optional) | For the live preview window. Everything else works headless over SSH. |
| Speaker | Any Bluetooth speaker (tested: Sony SRS-XG300), or HDMI/USB audio. |

## Software setup (on the Pi)

Tested on **Raspberry Pi OS (Debian 13 "trixie") Lite, 64-bit**.

```bash
# 1. Hailo driver, runtime, Python bindings (needs a reboot to load the driver)
sudo apt update
sudo apt install -y hailo-all python3-picamera2
sudo reboot

# 2. Check that the accelerator and camera are detected
hailortcli fw-control identify     # → Device Architecture: HAILO8
rpicam-hello --list-cameras        # → imx219

# 3. Get the code, configure, download models + voice
git clone https://github.com/caskeyvl/HALO.git halo && cd halo
cp .env.example .env               # then edit .env (see Configuration)
./scripts/get_models.sh            # vision models
./scripts/get_voices.sh            # Piper TTS + the voice set in .env
```

**Optional: a desktop for preview windows.** If you started from the Lite image and have a monitor attached:

```bash
sudo apt install -y rpd-wayland-core
sudo raspi-config nonint do_boot_behaviour B4   # boot to desktop, auto-login
sudo reboot
```

The scripts show their windows on the Pi's monitor even when launched over SSH (`DISPLAY=:0` is set automatically).

OpenCV, NumPy, Picamera2 and HailoRT come from apt. The only pip package is Piper, which `get_voices.sh` installs into
`.venv`. That venv is created with `--system-site-packages`, so every script can run with `.venv/bin/python`.

## Configuration

Everything you'd want to change lives in **`.env`** in the repo root. Copy `.env.example` to `.env`; every option is
documented there and has a working default, so only edit what's different for you. `.env` is gitignored, so API keys
and tokens are safe there. Real environment variables override the file, and command-line flags override both.

| Setting | What it picks |
|---|---|
| `CAMERA_TUNING`, `CAMERA_WIDTH/HEIGHT` | camera sensor tuning (NoIR or regular) and resolution |
| `FACE_BACKEND` | `hailo` (accelerator) or `cpu` (no accelerator needed) |
| `FACE_MATCH_THRESHOLD` | how similar a face must be to count as you |
| `TTS_VOICE` / `TTS_VOICE_URL` | any stock Piper voice by name, `glados`, or a URL to your own Piper model |
| `TTS_EFFECT` | `none` or `robot` |
| `AUDIO_BT_MAC` | Bluetooth speaker to reconnect before speaking (empty = default output) |
| `KNOCK_*` | knock node WiFi, Pi address, board, mic pins and detector tuning (baked into the firmware by `flash_knock.sh`) |
| `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` | who writes HALO's lines: a local model (Ollama, LM Studio, vLLM), any OpenAI-compatible API, Claude, or `none` for fixed lines |
| `PERSONA_FILE` | HALO's personality |
| `SENTRY_*`, `KNOCK_PORT` | how long a face must be in view, cooldowns, knock endpoint |
| `VOICE_ENABLED`, `STT_MODEL`, `KNOCK_SPEECH_*` | talking to HALO through the knock node's mic |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | where phone alerts go |

## Usage

All commands are run from the repo root on the Pi.

### 0. Aim the camera

```bash
.venv/bin/python preview.py --faces     # open http://<pi-ip>:8080 in a browser on any device on your network
```

Streams the camera to a web page, with green boxes on detected faces (the label is the face width in pixels; faces
under ~40 px are too small to recognize reliably). Use it to frame the door from where the camera is mounted. Only one
program can use the camera, so stop the sentry first.

### 1. Collect face crops of yourself

```bash
.venv/bin/python collect.py --count 400
```

Stand in front of the camera and vary the angle, distance, lighting and accessories (glasses, hat). A crop is only saved
when **exactly one** face is in view, so labels stay clean. Crops go to `data/me/` (aligned 112×112), and every 10th
full frame goes to `data/raw/me/`. Press `q` to stop early. `--delay 10` waits 10 s first, so you can walk to
where the camera will see you. Use `--label <name>` to collect other people.

### 2. Enroll

```bash
.venv/bin/python enroll.py
```

Embeds every crop and saves the average "me" embedding to `models/me_hailo.npz`. It prints how similar your own crops
are to that average and lists the least similar ones, which are worth checking for bad crops.

**Keep it learning.** While the sentry runs, it saves a crop of you every 20 s when it's confident it's you
(similarity ≥ 0.6, `SENTRY_AUTOCOLLECT_*` in `.env`), so new lighting, angles and clothes pile up in
`data/me/auto_*.jpg` as you come and go. To fold them in, or to add a deliberate batch in new lighting:

```bash
scripts/retrain.sh          # stop the sentry, re-enroll from data/me/ (incl. auto crops), restart the sentry
scripts/retrain.sh 100      # same, but first collect 100 new crops (10 s countdown)
```

The high threshold keeps strangers out of your enrollment; still, glance at the `auto_*` crops now and then and delete
any that aren't you.

### 3. Run live

```bash
.venv/bin/python live.py                    # backend + threshold from .env
.venv/bin/python live.py --thresh 0.5       # override the threshold for one run
.venv/bin/python live.py --no-window        # headless
```

Each face gets a box labeled `ME` (green) or `UNKNOWN` (red) with its cosine similarity to the enrolled embedding.

## Text-to-speech (Piper)

HALO talks using [Piper](https://github.com/OHF-Voice/piper1-gpl), a fast local neural TTS that runs on the Pi's CPU.
**The voice is up to you:** set `TTS_VOICE` in `.env` to any [Piper voice](https://huggingface.co/rhasspy/piper-voices)
(samples: [Piper voice samples](https://rhasspy.github.io/piper-samples/)), or point `TTS_VOICE_URL` at your own
trained Piper model. Then run `./scripts/get_voices.sh` to download it. Add `TTS_EFFECT=robot` for a synthetic-assistant
sound on any voice.

`TTS_VOICE=glados` uses a community GLaDOS-style model
([DavesArmoury/GLaDOS_TTS](https://huggingface.co/DavesArmoury/GLaDOS_TTS)), which is what the demo video uses. It's
trained on game audio, so it's downloaded at setup time and isn't included in this repo.

Try voices before picking one. `say.py` writes one clip per voice to `out/`:

```bash
.venv/bin/python say.py "Welcome home."                        # voice + effect from .env
.venv/bin/python say.py "Welcome home." -v glados amy jenny     # several voices (partial names work)
.venv/bin/python say.py "Welcome home." -v all --robot          # every downloaded voice, plain + robot
.venv/bin/python say.py "Welcome home." --play                  # also play on the Pi's audio output
./scripts/get_voices.sh --all                                   # download a comparison set of voices first
```

Working from another computer? `scripts/try_voices.sh "Welcome home." glados amy` runs `say.py` on the Pi (address
from `PI_HOST` in your local `.env`), copies the clips back and plays them locally with `mpv`.

Synthesis speed on the Pi 5 CPU (RTF = synthesis time ÷ audio length; lower is faster):

| Voice | Quality | RTF |
|---|---|---|
| glados-medium | medium | 0.11 |
| en_US-lessac / amy / hfc_female, en_GB-jenny_dioco / alba (medium) | medium | 0.11–0.15 |
| en_US-ljspeech / ryan, en_GB-cori (high) | high | 0.63–0.83 |

Medium voices produce ~9 s of speech per second of compute, so short alerts start almost instantly. High-quality voices
are 5–7× slower for little audible gain.

**Bluetooth speaker.** Pair it once on the Pi (put the speaker in pairing mode first):

```bash
bluetoothctl --timeout 20 scan on          # then find your speaker's MAC in: bluetoothctl devices
bluetoothctl pair <MAC> && bluetoothctl trust <MAC> && bluetoothctl connect <MAC>
wpctl status                               # the speaker should be the default (*) sink
```

Set `AUDIO_BT_MAC=<MAC>` in `.env` and HALO reconnects the speaker before speaking if it dropped (e.g. after a
power cycle). Bluetooth adds roughly 150–200 ms of output delay.

## The sentry (full pipeline)

`sentry.py` ties everything together: camera → face ID → decide → LLM writes the lines → speak at the door + text
your phone.

```bash
.venv/bin/python sentry.py                 # window on the Pi's monitor; press k to fake a knock, q to quit
.venv/bin/python sentry.py --no-window     # headless
curl -X POST http://<pi>:8765/knock        # knock from anywhere on the network (the knock node will do this)
```

| Event | Trigger | HALO does |
|---|---|---|
| `stranger` | unknown face in view for `SENTRY_STRANGER_SECONDS`, you're not in view | speaks + phone alert with snapshot |
| `knock_stranger` | knock while an unknown face is in view | speaks + phone alert |
| `knock_unseen` | knock, nobody in view | speaks + phone alert |
| `owner_home` | your face in view for `SENTRY_OWNER_SECONDS` | greets you (phone alert only if `SENTRY_ALERT_ON_OWNER`) |
| `conversation` | someone speaks to the knock node (`VOICE_ENABLED`) | transcribes, replies in persona (alert unless it's you) |

Knocks are ignored while you're in view, and there are no stranger alerts until you've been out of view for
`SENTRY_OWNER_GRACE` seconds (an "unknown" face right after you is almost always you at a bad angle). HALO ignores
the mic, for speech and knocks, while it's talking. Cooldowns (`SENTRY_ALERT_COOLDOWN`, `SENTRY_GREET_COOLDOWN`) stop
repeats.

**The LLM is optional and swappable** (`LLM_PROVIDER` in `.env`):

| `LLM_PROVIDER` | Example settings |
|---|---|
| `none` | fixed lines, no network needed |
| `anthropic` | `LLM_API_KEY=sk-ant-...`, `LLM_MODEL=claude-opus-5-5` |
| `ollama` (local model) | `LLM_BASE_URL=http://<server>:11434`, `LLM_MODEL=huihui_ai/qwen3.5-abliterated:9b`, `LLM_NO_THINKING=true` |
| `openai` (LM Studio, vLLM, hosted APIs) | `LLM_BASE_URL=<provider>/v1`, `LLM_MODEL=...`, `LLM_API_KEY=...` |

The LLM gets the event, the time, the door snapshot and the persona from `prompts/persona.md` (`PERSONA_FILE`). It
returns JSON with `speech` (said out loud) and `alert` (texted to you). If it errors or takes longer than
`LLM_TIMEOUT`, HALO uses fixed fallback lines, so an outage never stops an alert.

**Running the LLM on your own server with Ollama** (any Linux box with an NVIDIA GPU, 8 GB VRAM is enough):

```bash
curl -fsSL https://ollama.com/install.sh | sh
sudo systemctl edit ollama        # add the two lines below under [Service], then save
#   Environment="OLLAMA_HOST=0.0.0.0"      # listen on the network, not just localhost
#   Environment="OLLAMA_KEEP_ALIVE=-1"     # never unload the model (a reload takes seconds)
sudo systemctl restart ollama
ollama pull huihui_ai/qwen3.5-abliterated:9b
```

Use `LLM_PROVIDER=ollama`, not `openai`, for Ollama: its OpenAI-compatible endpoint ignores "no thinking" when an
image is attached, and replies took over 6 s. The native API answers in about 2 s with the snapshot (9B Q4 on an
RTX 2070 Super). With two GPUs, Ollama puts the model on the one with the most free memory; pin it with
`Environment="CUDA_VISIBLE_DEVICES=<GPU UUID from nvidia-smi -L>"`.

**Phone alerts** use a Telegram bot: set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` (instructions in `.env.example`).

Every event is appended to `logs/events.csv`: which LLM answered, LLM latency, TTS latency, event→audio time,
Telegram latency, and the exact lines.

## Knock node (ESP32)

An ESP32 with an INMP441 I2S microphone listens by the door and POSTs knocks to the sentry. Tested board: an
ESP32-DevKitC (ESP32-WROOM-32); an ESP32-S3 works too (set `KNOCK_FQBN` and pins in `.env`).

| INMP441 | ESP32-DevKitC |
|---|---|
| VDD | 3V3 |
| GND | GND |
| L/R | GND (selects the left channel; don't leave it floating) |
| SCK | GPIO 33 (`KNOCK_PIN_SCK`) |
| WS | GPIO 25 (`KNOCK_PIN_WS`) |
| SD | GPIO 32 (`KNOCK_PIN_SD`) |

Any free GPIO works for the three signals; the board's "SCK"/"SD" labels are for SPI/SD cards and don't need to
match. Avoid the flash pins (GPIO 6–11 on a classic ESP32, marked "!" on the DevKitC pinout) and strapping pins
(0, 2, 5, 12, 15).

Set `KNOCK_WIFI_SSID`, `KNOCK_WIFI_PASS` and `KNOCK_HALO_HOST` (the Pi's IP, from `hostname -I`) in `.env`, then flash
from any computer with [arduino-cli](https://arduino.github.io/arduino-cli/):

```bash
scripts/flash_knock.sh --monitor     # generates firmware/knock_node/config.h from .env, compiles, uploads, shows levels
```

**How it detects a knock:** 16 kHz audio in 10 ms frames, high-pass filtered. An *onset* is a frame whose energy jumps
above `KNOCK_ONSET_RATIO` × an adaptive noise floor and above `KNOCK_MIN_ONSET_DB`. `KNOCK_MIN_KNOCKS` onsets within
`KNOCK_WINDOW_MS` count as a knock. The serial monitor prints the noise floor and peak level every second: set
`KNOCK_MIN_ONSET_DB` a little above the peaks your room makes without knocking.

With `KNOCK_SEND_CLIPS=true`, each knock's 1.5 s of audio is uploaded to the Pi (`data/knock_clips/`), so the node
builds the dataset for a trained knock classifier.

## Talking to HALO (voice)

With `VOICE_ENABLED=true`, the knock node also listens for speech. Speech is *sustained* sound (a smoothed level above
`KNOCK_SPEECH_RATIO` × the noise floor for `KNOCK_SPEECH_START_MS`), unlike a knock's sharp spike. When it hears
speech it opens a TCP connection to the Pi (`SPEECH_PORT`) and streams raw 16 kHz audio, starting with 0.5 s of
pre-roll so the first word isn't cut, until `KNOCK_SPEECH_END_MS` of quiet. Knocks are suppressed while someone talks.

On the Pi, [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (`STT_MODEL`, default `base.en`, int8 on
the CPU) transcribes it. The LLM then replies in persona, knowing who the camera sees and the last few exchanges.
Unless you are the one talking, you get a Telegram message with what was said. The Pi ignores the mic while HALO is
speaking and for `VOICE_ECHO_GUARD` seconds after, so it doesn't answer itself.

```bash
# in .env: VOICE_ENABLED=true, then
scripts/flash_knock.sh            # the node needs the new setting baked in
.venv/bin/python sentry.py
```

Measured on the Pi 5: transcription 2.0–2.7 s per sentence (`base.en`), talk → spoken reply 2.5–3.5 s with fixed
lines. `tiny.en` is faster but less accurate. Each utterance is saved to `logs/utterances/` for debugging.
With speech-to-text on a GPU server (below) and the local LLM, the Pi took 3.1–4.1 s from receiving a sentence to
HALO's reply starting, over 7 live exchanges (~0.4 s transcription, ~2 s LLM, ~0.7 s TTS and Bluetooth). Add the
node's end-of-speech wait (`KNOCK_SPEECH_END_MS`, 0.5 s) for the time from when you stop talking.

**Faster, more accurate: transcribe on a GPU.** `server/stt_server.py` runs faster-whisper on any machine with an
NVIDIA GPU (the same box as Ollama works). With [uv](https://docs.astral.sh/uv/) it installs its own Python and CUDA
libraries, so no system CUDA is needed:

```bash
# on the GPU machine
CUDA_VISIBLE_DEVICES=GPU-<uuid from nvidia-smi -L> STT_MODEL=medium.en uv run stt_server.py   # listens on :8770
```

Then set `STT_URL=http://<gpu-machine>:8770` in the Pi's `.env`. If the server is down or takes longer than
`STT_URL_TIMEOUT`, the Pi transcribes on its own CPU instead.

| 3–3.5 s noisy test sentences | Time per sentence | Accuracy |
|---|---|---|
| `base.en`, int8, Pi 5 CPU | 3.0–3.8 s | 3/3 word-perfect |
| `medium.en`, fp16, RTX 3050 (`stt_server.py`) | 0.43–0.47 s, including the network | 3/3 word-perfect |

`medium.en` is a much bigger model (769M vs 74M parameters), so it holds up better on real, messy speech; on these
clean-ish tests both were perfect.

## How it works

```
camera (1280x720) ──► face detector ──► 5-point alignment ──► face embedding ──► cosine similarity ──► ME / UNKNOWN
                      SCRFD-10G          (CPU, OpenCV)        ArcFace-MobileFaceNet   vs. enrolled mean
                      [Hailo-8]                               [Hailo-8]
```

- **Detection:** SCRFD-10G (640×640 input, letterboxed). The HEF returns raw score/box/landmark maps at strides
  8/16/32; anchor decoding and NMS run in NumPy (`halo/face_hailo.py`).
- **Alignment:** a similarity transform maps the 5 landmarks onto the standard ArcFace 112×112 template.
- **Embedding:** ArcFace-MobileFaceNet → 512-d, L2-normalized. Faces are converted to grayscale first, so day footage, IR
  night footage and the grayscale LFW negatives look alike to the model.
- Both networks share one Hailo device through the HailoRT scheduler. The Pi's CPU stays free for the rest of the
  system (sentry logic, TTS).

### CPU baseline (for benchmarking)

Every script takes `--backend cpu`, which swaps in OpenCV's **YuNet** detector and **SFace** embedder running on the
Pi's CPU. Embeddings from the two backends aren't compatible, so each needs its own enrollment:

```bash
.venv/bin/python enroll.py --backend cpu    # → models/me_cpu.npz
.venv/bin/python live.py   --backend cpu
```

## Benchmarks

```bash
.venv/bin/python bench.py                          # Hailo-8 vs CPU on the same 200 camera frames → logs/bench.json
.venv/bin/python live.py --log logs/hailo.csv      # per-frame latencies during live use
```

`bench.py` times detection, embedding (per face, and batched on the Hailo) and a one-face frame, and records how
many CPU cores each backend keeps busy (process CPU time ÷ wall time). The sentry logs every event's LLM, TTS and
Telegram latency to `logs/events.csv`.

Results on a Pi 5 (16 GB), 200 frames at 1280×720, mean (raw numbers: [`results/bench.json`](results/bench.json)):

| Stage | Hailo-8 (SCRFD-10G + ArcFace-MobileFaceNet) | Pi 5 CPU (YuNet + SFace) |
|---|---|---|
| Face detection | 7.2 ms · 138 fps | 30.0 ms · 33 fps |
| Embedding, per face | 1.6 ms (0.9 ms in a batch of 4) | 21.0 ms |
| Full frame (detect + 1 face) | 19.9 ms · 50 fps | 50.9 ms · 20 fps |
| CPU cores busy (of 4) during a full frame | 0.52 | 3.74 |
| CPU time per frame | ≈10 ms | ≈190 ms |
| Model size | 11.3 MB (int8 HEF) | 38.9 MB (ONNX) |

The Hailo path uses about 18× less CPU time per frame and runs 2.6× faster. Alternating the two networks costs more
than running each alone (7.2 + 1.6 ms vs 19.9 ms per frame), most likely from the HailoRT scheduler switching networks
on the chip.

## Repo layout

```
halo/
  __init__.py      backend selector (get_engine) + display env defaults
  config.py        loads .env; get()/get_float()/get_bool() for settings
  camera.py        Picamera2 setup (tuning + resolution from .env, BGR frames)
  tts.py           Piper voice lookup, synthesis, effects, playback
  llm.py           event → spoken line + phone text (anthropic | ollama | openai-compatible | none), with fallback
  alerts.py        Telegram bot alerts with snapshot
  stt.py           speech-to-text (faster-whisper) for voice
  face_hailo.py    SCRFD + ArcFace on Hailo-8: decode, NMS, alignment, embeddings
  face_cpu.py      YuNet + SFace on CPU (baseline)
collect.py         capture aligned face crops for a label
enroll.py          crops → enrolled mean embedding
live.py            live ME/UNKNOWN labeling + latency logging
scripts/retrain.sh re-enroll your face (optionally collect more first) and restart the sentry
server/stt_server.py  speech-to-text server for a GPU machine (faster-whisper)
preview.py         camera preview in a browser (MJPEG over HTTP), for aiming the camera
bench.py           Hailo-8 vs CPU benchmark → logs/bench.json
firmware/knock_node/  ESP32 knock + speech node (Arduino)
.env.example       every setting, documented — copy to .env
say.py             synthesize a line with one or more Piper voices
sentry.py          the full pipeline: face ID + knocks → decide → LLM → speak + alert
prompts/persona.md HALO's personality (LLM system prompt)
scripts/
  get_models.sh    downloads all pretrained vision models into models/
  get_voices.sh    installs Piper into .venv and downloads the .env voice (or --all) into voices/
  try_voices.sh    (desktop) run say.py on the Pi and play the results locally
  flash_knock.sh   build + flash the knock node with settings from .env
models/            downloaded models + enrollment files (not committed)
data/              collected face crops (not committed: these are photos of people)
voices/            Piper voices (not committed)
```

## Models and credits

| Model | Source | Use |
|---|---|---|
| SCRFD-10G | [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo) v2.17.0, compiled for Hailo-8 | face detection |
| ArcFace-MobileFaceNet | Hailo Model Zoo v2.17.0, compiled for Hailo-8 | face embeddings |
| YuNet (2023mar) | [OpenCV Zoo](https://github.com/opencv/opencv_zoo) | CPU face detection |
| SFace (2021dec) | OpenCV Zoo | CPU face embeddings |

## Troubleshooting

- **`qt.qpa.xcb: could not connect to display`**: no desktop is running. Install one (see setup) or use `--no-window`.
- **Pink/purple image**: the NoIR camera has no IR filter. `halo/camera.py` already loads the `imx219_noir.json` tuning file, which helps.
- **`/dev/hailo0` missing**: reboot after installing `hailo-all`, and check `lspci | grep Hailo`.
- **Pi has internet but SSH times out (and knocks stop arriving)**: some routers stop forwarding LAN traffic to an idle WiFi client. On the Pi, `sudo nmcli con up "<your wifi>"` brings it back right away. To prevent it, run `sudo scripts/wifi_keepalive.sh` once: it installs a small service that pings the router every 30 s (`--remove` uninstalls it). Also turn off WiFi power saving: `sudo nmcli con modify "<your wifi>" 802-11-wireless.powersave 2`.
