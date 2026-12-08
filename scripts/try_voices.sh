#!/usr/bin/env bash
# Desktop helper: synthesize a line on the Pi, copy it back, and play it here.
#   scripts/try_voices.sh "Hello there"                        # voice from the Pi's .env
#   scripts/try_voices.sh "Hello there" glados amy jenny       # compare a few
#   scripts/try_voices.sh "Hello there" all --robot            # everything, plus robot FX
# Pi address: PI_HOST in .env (or PI=user@host on the command line).
set -euo pipefail
set -a; [ -f "$(dirname "$0")/../.env" ] && . "$(dirname "$0")/../.env"; set +a
PI=${PI:-${PI_HOST:-pi@raspberrypi.local}}
text=$1; shift
voices=(); flags=()
for a in "$@"; do [[ $a == --* ]] && flags+=("$a") || voices+=("$a"); done
vflag=""; [ ${#voices[@]} -gt 0 ] && vflag="-v ${voices[*]}"   # none given → Pi's .env decides

ssh "$PI" "cd ~/halo && .venv/bin/python say.py $(printf '%q' "$text") $vflag ${flags[*]:-}"
here=$(dirname "$0")/../out
mkdir -p "$here" && rm -f "$here"/*.wav
rsync -a "$PI:halo/out/" "$here/"
mpv --no-video --term-playing-msg='▶ ${filename}' "$here"/*.wav
