"""Live push notifications via ntfy.sh."""

from __future__ import annotations

import os
from pathlib import Path

import requests
from dotenv import load_dotenv

# Load local .env first; fall back silently if absent.
load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv()

DEFAULT_NTFY_TOPIC = "brew-to-agent-demo"


def get_ntfy_topic() -> str:
    """Return the configured NTFY_TOPIC from environment or default."""
    topic = os.getenv("NTFY_TOPIC", "").strip()
    return topic or DEFAULT_NTFY_TOPIC


def _sanitize_header(value: str) -> str:
    """Make HTTP header text safe for latin-1 encoding and single-line headers."""
    cleaned = " ".join(value.replace("\r", " ").replace("\n", " ").split())
    return cleaned.encode("ascii", errors="ignore").decode("ascii").strip() or "Brew-to-Agent"


def send_push_alert(topic: str, title: str, message: str) -> bool:
    """Send a push notification via ntfy.sh.

    Args:
        topic: ntfy.sh topic name (falls back to NTFY_TOPIC env var if empty).
        title: Notification title.
        message: Notification body text.

    Returns:
        True if ntfy.sh responded with HTTP 2xx, False otherwise.
    """
    target_topic = (topic or "").strip() or get_ntfy_topic()
    url = f"https://ntfy.sh/{target_topic}"
    headers = {
        "Title": _sanitize_header(title),
        "Priority": "default",
    }
    try:
        response = requests.post(
            url,
            data=message.encode("utf-8"),
            headers=headers,
            timeout=5,
        )
        return 200 <= response.status_code < 300
    except requests.RequestException:
        return False
