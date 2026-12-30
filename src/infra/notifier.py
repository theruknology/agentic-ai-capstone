import requests

from src import config
from src.infra.logger import logger


def send_alert(name: str, score: float, reason: str) -> bool:
    """Tell the team on Discord that a CV is worth reading. Never stops the worker if it fails."""
    if not config.DISCORD_WEBHOOK_URL:
        return False
    message = {
        "username": "CV Screener",
        "embeds": [
            {"title": f"Worth a look: {name}", "description": f"Match: {score:.0f}/100\n\n{reason[:1500]}", "color": 0x2E7D32}
        ],
        "allowed_mentions": {"parse": []},  # text from a CV must not be able to ping anyone
    }
    try:
        requests.post(config.DISCORD_WEBHOOK_URL, json=message, timeout=10).raise_for_status()
        return True
    except requests.RequestException as exc:
        logger.warning("Discord alert failed: %s", type(exc).__name__)  # the full error contains the secret URL
        return False
