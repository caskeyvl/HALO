"""Phone alerts via a Telegram bot (TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID in .env). No-op if unset."""
import time

import requests

from . import config


def enabled():
    return bool(config.get("TELEGRAM_BOT_TOKEN") and config.get("TELEGRAM_CHAT_ID"))


def send(text, jpeg=None):
    """→ (ok, ms, error). Sends a photo with caption if jpeg is given, else a text message."""
    if not enabled():
        return False, 0.0, "telegram not configured"
    api = f"https://api.telegram.org/bot{config.get('TELEGRAM_BOT_TOKEN')}"
    chat = config.get("TELEGRAM_CHAT_ID")
    t = time.perf_counter()
    try:
        if jpeg is not None:
            r = requests.post(f"{api}/sendPhoto", data={"chat_id": chat, "caption": text[:1024]},
                              files={"photo": ("door.jpg", jpeg, "image/jpeg")}, timeout=15)
        else:
            r = requests.post(f"{api}/sendMessage", data={"chat_id": chat, "text": text}, timeout=15)
        r.raise_for_status()
        return True, (time.perf_counter() - t) * 1000, ""
    except Exception as e:
        # don't echo the URL (it contains the bot token)
        return False, (time.perf_counter() - t) * 1000, type(e).__name__
