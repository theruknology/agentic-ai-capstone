"""Paths and settings, read from the environment once."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
INBOX_DIR = DATA_DIR / "inbox"
PROCESSED_DIR = DATA_DIR / "processed"
JOB_FILE = DATA_DIR / "jobs" / "current_job.txt"
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", ROOT / "reports"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ROOT / "chroma_db"))

MODEL_NAME = os.getenv("MODEL_NAME", "openai/gpt-oss-120b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL")

MAX_ATTEMPTS = 3        # screening attempts before a person has to look
MAX_TOOL_ROUNDS = 3     # tool calls the planner may make before it must answer
MAX_CONTEXT_CHARS = 12_000  # longer CVs are cut down to their most relevant parts
ALERT_SCORE = 80
