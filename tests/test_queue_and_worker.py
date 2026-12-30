import json

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from src import config
from src.infra import queue
from src.infra.privacy import redact_contacts
from src.worker import Worker
from tests.conftest import REJECT


def make_pdf(path, text):
    writer = PdfWriter()
    page = writer.add_blank_page(600, 800)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)
    return path.read_bytes()


@pytest.fixture
def pdf(tmp_path):
    return make_pdf(tmp_path / "cv.pdf", "Python developer sam@example.com +971 50 123 4567")


def test_oldest_application_first(client, pdf):
    first, second = queue.submit(client, "A", "", pdf), queue.submit(client, "B", "", pdf)
    assert [queue.take(client, 1), queue.take(client, 1)] == [first, second]


def test_same_file_name_does_not_overwrite(client, pdf):
    assert queue.submit(client, "A", "", pdf) != queue.submit(client, "B", "", pdf)
    assert len(list(config.INBOX_DIR.iterdir())) == 2


def test_unfinished_work_goes_back_in_order(client, pdf):
    ids = [queue.submit(client, n, "", pdf) for n in "ABC"]
    queue.take(client, 1), queue.take(client, 1)
    assert queue.recover(client) == 2
    assert client.lrange(queue.QUEUE, 0, -1) == ids


def test_rejects_files_that_are_not_pdfs(client):
    with pytest.raises(ValueError):
        queue.submit(client, "A", "", b"hello")


def test_full_run_saves_a_report_without_leaking_contacts(client, pdf, store, make_agents):
    agents, llm = make_agents()
    candidate = queue.submit(client, "Sam", "sam@example.com", pdf)
    assert Worker(client, agents, store).handle(queue.take(client, 1)) == "completed"
    report = json.loads((config.REPORTS_DIR / f"{candidate}.json").read_text())
    assert report["name"] == "Sam" and not report["needs_review"]
    assert client.hget(queue.key(candidate), "status") == "completed" and client.llen(queue.ACTIVE) == 0
    everything = str(llm.prompts)
    assert "Python developer" in everything
    assert "sam@example.com" not in everything and "123 4567" not in everything


def test_unapproved_report_is_flagged_and_sends_no_alert(client, pdf, store, make_agents, monkeypatch):
    alerts = []
    monkeypatch.setattr("src.worker.send_alert", lambda *a: alerts.append(a))
    agents, _ = make_agents(critic=REJECT)
    candidate = queue.submit(client, "Sam", "", pdf)
    Worker(client, agents, store).handle(queue.take(client, 1))
    assert json.loads((config.REPORTS_DIR / f"{candidate}.json").read_text())["needs_review"]
    assert alerts == []


def test_bad_pdf_is_marked_failed_and_the_queue_moves_on(client, store, make_agents):
    agents, _ = make_agents()
    candidate = queue.submit(client, "Sam", "", b"%PDF broken")
    assert Worker(client, agents, store).handle(queue.take(client, 1)) == "failed"
    assert client.hget(queue.key(candidate), "status") == "failed" and client.llen(queue.ACTIVE) == 0


def test_redaction_keeps_dates():
    text = redact_contacts("sam@x.com (412) 268-2064 linkedin.com/in/sam 2019 - 2023 GPA 3.65")
    assert text == "[email removed] [phone removed] [link removed] 2019 - 2023 GPA 3.65"
