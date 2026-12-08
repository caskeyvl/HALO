#!/usr/bin/env bash
# Install Piper TTS into .venv and download the voice set in .env (run from the repo root).
#   ./scripts/get_voices.sh                 # the voice from .env (TTS_VOICE / TTS_VOICE_URL)
#   ./scripts/get_voices.sh glados amy ...  # specific voices (Piper names, partial names not allowed here)
#   ./scripts/get_voices.sh --all           # a comparison set of stock English voices + glados
set -euo pipefail
set -a; [ -f .env ] && . ./.env; set +a

[ -d .venv ] || python3 -m venv --system-site-packages .venv   # keeps apt's picamera2 / hailo / cv2 visible
.venv/bin/pip install -q piper-tts anthropic requests faster-whisper
mkdir -p voices

fetch_url() {  # <url of .onnx> → voices/<name>.onnx + .onnx.json
  local name; name=$(basename "$1" .onnx)
  for ext in onnx onnx.json; do
    [ -f "voices/$name.$ext" ] || curl -sSfL -o "voices/$name.$ext" "$1${ext#onnx}"
  done
}

# GLaDOS-style voice: community Piper model (DavesArmoury/GLaDOS_TTS on Hugging Face).
# Trained on game audio, so it's downloaded here and never committed to the repo.
get_glados() {
  local B=https://huggingface.co/DavesArmoury/GLaDOS_TTS/resolve/main
  [ -f voices/glados-medium.onnx ]      || curl -sSfL -o voices/glados-medium.onnx      "$B/glados_piper_medium.onnx"
  [ -f voices/glados-medium.onnx.json ] || curl -sSfL -o voices/glados-medium.onnx.json "$B/glados_piper_medium.onnx.json"
}

if [ "${1:-}" = "--all" ]; then
  want=(glados en_US-lessac-medium en_US-amy-medium en_US-ljspeech-high en_US-hfc_female-medium en_GB-jenny_dioco-medium
        en_GB-alba-medium en_GB-cori-high en_US-ryan-high en_GB-northern_english_male-medium en_US-libritts_r-medium)
elif [ $# -gt 0 ]; then
  want=("$@")
elif [ -n "${TTS_VOICE_URL:-}" ]; then
  fetch_url "$TTS_VOICE_URL"; want=()
else
  want=("${TTS_VOICE:-en_US-lessac-medium}")
fi

stock=()
for v in "${want[@]}"; do
  case $v in glados|glados-medium) get_glados ;; *) stock+=("$v") ;; esac
done
[ ${#stock[@]} -gt 0 ] && .venv/bin/python -m piper.download_voices --data-dir voices "${stock[@]}"
ls voices/*.onnx
