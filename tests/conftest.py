"""A scripted model and simple embeddings, so the tests need no API key, download or Redis server."""
import hashlib
import json
import re

import fakeredis
import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

from src import config
from src.ai_engine.agents import HiringAgents
from src.ai_engine.rag import ResumeStore

PLAN = {"steps": ["Compare skills"], "logic": "Simple role"}
SCREEN = {"match_score": 82, "matching_skills": ["Python"], "missing_skills": ["Kubernetes"], "reasoning": "Solid Python."}
QUESTIONS = {"questions": ["How would you deploy this?"], "difficulty": "medium"}
ASSESS = {"tasks": ["Build a small API"], "evaluation_criteria": "It works"}
PASS = {"critique_passed": True, "critic_feedback": "", "issues": []}
REJECT = {"critique_passed": False, "critic_feedback": "Kafka is not in the CV", "issues": ["Kafka"]}


class ScriptedLLM:
    """Answers according to which agent is asking, and remembers every prompt."""

    def __init__(self, **answers):
        base = {"plan": PLAN, "screen": SCREEN, "questions": QUESTIONS, "assess": ASSESS, "critic": PASS, "skill": {"shown": False}}
        self.answers = {**base, **answers}
        self.prompts = {name: [] for name in self.answers}

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        system = messages[0].content
        name = next(
            n
            for n, start in {
                "plan": "You plan how", "screen": "You compare", "questions": "You write technical",
                "assess": "You design", "critic": "You check another", "skill": "You check whether",
            }.items()
            if system.startswith(start)
        )
        self.prompts[name].append(list(messages))
        answer = self.answers[name]
        if isinstance(answer, list):
            answer = answer.pop(0) if len(answer) > 1 else answer[0]
        if isinstance(answer, AIMessage):
            return answer
        return AIMessage(content=answer if isinstance(answer, str) else json.dumps(answer))


class WordEmbeddings(Embeddings):
    """Texts that share words end up close together."""

    def embed_query(self, text):
        vector = [0.0] * 256
        for word in re.findall(r"\w+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1.0
        return vector

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


@pytest.fixture
def store(tmp_path):
    return ResumeStore(WordEmbeddings(), tmp_path / "chroma")


@pytest.fixture
def client():
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture
def make_agents():
    def build(**answers):
        llm = ScriptedLLM(**answers)
        return HiringAgents(llm), llm

    return build


@pytest.fixture(autouse=True)
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INBOX_DIR", tmp_path / "inbox")
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "JOB_FILE", tmp_path / "job.txt")
    monkeypatch.setattr(config, "DISCORD_WEBHOOK_URL", None)
    config.JOB_FILE.write_text("Python developer with Kubernetes", encoding="utf-8")
