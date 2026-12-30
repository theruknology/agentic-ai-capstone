"""Takes applications from the queue and screens them one at a time. Run: python -m src.worker"""
import shutil
import time

import redis
from pypdf import PdfReader

from src import config, reports
from src.ai_engine.agents import HiringAgents
from src.ai_engine.graph import build_graph
from src.ai_engine.rag import ResumeStore
from src.infra import queue
from src.infra.db import get_redis_client
from src.infra.logger import logger
from src.infra.notifier import send_alert
from src.infra.privacy import redact_contacts


def read_pdf(path) -> str:
    text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages).strip()
    if not text:
        raise ValueError("No text found. The PDF may be a scan.")
    return text


class Worker:
    def __init__(self, client, agents, store):
        self.client = client
        self.store = store
        self.graph = build_graph(agents, store)

    def screen(self, candidate_id: str) -> dict:
        person = self.client.hgetall(queue.key(candidate_id))
        text = redact_contacts(read_pdf(config.INBOX_DIR / f"{candidate_id}.pdf"))
        job = config.JOB_FILE.read_text(encoding="utf-8")
        self.store.add(candidate_id, text)
        state = self.graph.invoke(
            {
                "candidate_id": candidate_id,
                "job": job,
                "full_text": text,
                "cv": self.store.context_for(candidate_id, text, job),
            }
        )
        return reports.save(candidate_id, person, state)

    def handle(self, candidate_id: str) -> str:
        """Screen one application. A failure is recorded and never blocks the next one."""
        logger.info("Screening %s", candidate_id)
        self.client.hset(queue.key(candidate_id), "status", "processing")
        try:
            report = self.screen(candidate_id)
        except Exception as exc:  # noqa: BLE001 - one bad CV must not stop the others
            logger.exception("Could not screen %s", candidate_id)
            self.client.hset(queue.key(candidate_id), "error", str(exc)[:300])
            queue.finish(self.client, candidate_id, "failed")
            return "failed"
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        name = f"{candidate_id}.pdf"
        queue.finish(self.client, candidate_id, "completed")
        shutil.move(config.INBOX_DIR / name, config.PROCESSED_DIR / name)
        if report["match_score"] >= config.ALERT_SCORE and not report["needs_review"]:
            send_alert(report["name"], report["match_score"], report["screening"]["reasoning"])
        return "completed"

    def run(self) -> None:
        recovered = queue.recover(self.client)
        logger.info("Worker ready. %d unfinished application(s) put back in the queue", recovered)
        while True:
            try:
                candidate_id = queue.take(self.client)
            except redis.RedisError as exc:
                logger.error("Redis problem, trying again: %s", exc)
                time.sleep(2)
                continue
            if candidate_id:
                self.handle(candidate_id)


if __name__ == "__main__":
    Worker(get_redis_client(), HiringAgents(), ResumeStore()).run()
