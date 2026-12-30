from src import config
from src.ai_engine.rag import confirm_missing, mentions


def test_search_never_mixes_candidates(store):
    store.add("a", "Python and Django")
    store.add("b", "Kubernetes and Docker")
    assert store.search("a", "Kubernetes") == ["Python and Django"]


def test_adding_again_replaces_the_old_cv(store):
    store.add("a", "Old text about Java")
    store.add("a", "New text about Go")
    assert store.search("a", "Java", k=5) == ["New text about Go"]


def test_mentions_matches_whole_skills():
    assert mentions("Java", "Java, Python") and not mentions("Java", "JavaScript")
    assert mentions("C++", "C++ and Rust") and not mentions("C", "C++ and Rust")


def test_only_skills_the_cv_shows_are_removed(store, make_agents):
    text = "Python developer. Ran container orchestration for a team."
    store.add("a", text)
    agents, llm = make_agents(skill=[{"shown": True}, {"shown": False}])
    assert confirm_missing(["python", "Kubernetes", "Kafka"], "a", text, store, agents) == ["Kafka"]
    assert len(llm.prompts["skill"]) == 2  # Python was settled without asking the model


def test_long_cv_is_cut_to_the_relevant_parts(store, monkeypatch):
    monkeypatch.setattr(config, "MAX_CONTEXT_CHARS", 1000)
    text = "gardening " * 300 + "kubernetes " * 80 + "painting " * 300
    store.add("a", text)
    context = store.context_for("a", text, "kubernetes")
    assert "kubernetes" in context and len(context) < len(text)
