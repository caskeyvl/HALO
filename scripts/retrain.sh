#!/usr/bin/env bash
# Re-enroll your face on the Pi, optionally collecting more crops first. Stops the sentry (it holds the camera and
# the Hailo), enrolls, then starts the sentry again in the background (log: logs/sentry.log).
#   scripts/retrain.sh          re-enroll from data/me/ (includes the auto_*.jpg crops the sentry collected)
#   scripts/retrain.sh 100      first collect 100 new crops (10 s countdown to get in position), then re-enroll
set -euo pipefail
cd "$(dirname "$0")/.."
COUNT=${1:-0}

pkill -f "[v]env/bin/python -u sentry.py" && echo "stopped sentry" && sleep 2 || true
if [ "$COUNT" -gt 0 ]; then
    .venv/bin/python collect.py --count "$COUNT" --delay 10
fi
echo "crops: $(ls data/me/*.jpg | wc -l) ($(ls data/me/auto_*.jpg 2>/dev/null | wc -l) auto-collected)"
.venv/bin/python enroll.py
mkdir -p logs
(nohup .venv/bin/python -u sentry.py > logs/sentry.log 2>&1 < /dev/null &)
echo "sentry restarted (tail -f logs/sentry.log)"
