"""Applications waiting to be screened, oldest first.

A job moves to a second list while it is being worked on. If the worker dies halfway,
the job is still there and goes back to the front of the queue on the next start.
"""
import uuid
from datetime import UTC, datetime

from src import config

QUEUE = "resume_queue"
ACTIVE = "resume_active"


def key(candidate_id: str) -> str:
    return f"candidate:{candidate_id}"


def submit(client, name: str, email: str, pdf: bytes) -> str:
    """Save a CV under a new ID, so two files called resume.pdf cannot overwrite each other."""
    if not pdf.startswith(b"%PDF"):
        raise ValueError("That file is not a PDF.")
    candidate_id = uuid.uuid4().hex
    config.INBOX_DIR.mkdir(parents=True, exist_ok=True)
    (config.INBOX_DIR / f"{candidate_id}.pdf").write_bytes(pdf)
    client.hset(
        key(candidate_id),
        mapping={
            "name": name,
            "email": email,
            "status": "queued",
            "submitted_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )
    client.rpush(QUEUE, candidate_id)
    return candidate_id


def take(client, timeout: int = 5) -> str | None:
    return client.blmove(QUEUE, ACTIVE, timeout, "LEFT", "RIGHT")


def finish(client, candidate_id: str, status: str) -> None:
    client.hset(key(candidate_id), "status", status)
    client.lrem(ACTIVE, 1, candidate_id)


def recover(client) -> int:
    """Put jobs a stopped worker left behind back at the front, in their original order."""
    count = 0
    while client.lmove(ACTIVE, QUEUE, "RIGHT", "LEFT"):
        count += 1
    return count
