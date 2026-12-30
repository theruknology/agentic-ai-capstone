from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.infra import queue
from src.worker import Worker
from tests.conftest import REJECT
from tests.test_queue_and_worker import make_pdf

PAGES = Path(__file__).parent.parent / "src" / "ui"


@pytest.fixture(autouse=True)
def use_test_redis(client, monkeypatch):
    monkeypatch.setattr("src.infra.db.get_redis_client", lambda: client)


def test_candidate_page_shows_the_job():
    page = AppTest.from_file(PAGES / "candidate_portal.py", default_timeout=30).run()
    assert not page.exception
    assert "Python developer with Kubernetes" in page.text[0].value


def test_dashboard_before_any_results():
    page = AppTest.from_file(PAGES / "recruiter_dash.py", default_timeout=30).run()
    assert not page.exception
    assert "Nothing screened yet" in page.info[0].value


def test_dashboard_warns_about_unapproved_results(client, store, make_agents, tmp_path):
    agents, _ = make_agents(critic=REJECT)
    queue.submit(client, "Sam", "", make_pdf(tmp_path / "cv.pdf", "Python developer"))
    Worker(client, agents, store).handle(queue.take(client, 1))
    page = AppTest.from_file(PAGES / "recruiter_dash.py", default_timeout=30).run()
    assert not page.exception
    assert "Kafka" in page.warning[0].value
