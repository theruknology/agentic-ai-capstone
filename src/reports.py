"""Save and load screening reports, one JSON file per application."""
import json
from datetime import UTC, datetime

from src import config


def save(candidate_id: str, person: dict, state: dict) -> dict:
    passed = state["critique"]["critique_passed"]
    report = {
        "candidate_id": candidate_id,
        "name": person.get("name", "Unknown"),
        "email": person.get("email", ""),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": config.MODEL_NAME,
        "match_score": state["screening"]["match_score"],
        "needs_review": not passed,  # the critic never approved it, so do not rely on the score
        "attempts": state["attempts"],
        "plan": state["plan"],
        "screening": state["screening"],
        "questions": state["questions"],
        "assessment": state["assessment"],
        "critique": state["critique"],
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.REPORTS_DIR / f"{candidate_id}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def load_all() -> list[dict]:
    if not config.REPORTS_DIR.exists():
        return []
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in config.REPORTS_DIR.glob("*.json")]
    return sorted(reports, key=lambda r: r["match_score"], reverse=True)
