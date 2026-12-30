"""Search inside one candidate's CV. Results never mix candidates."""
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config


class ResumeStore:
    def __init__(self, embeddings=None, persist_dir=None):
        from langchain_chroma import Chroma

        if embeddings is None:
            from langchain_huggingface import HuggingFaceEmbeddings

            embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
        self.db = Chroma(
            collection_name="resumes",
            embedding_function=embeddings,
            persist_directory=str(persist_dir or config.CHROMA_DIR),
        )
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    def add(self, candidate_id: str, text: str) -> int:
        """Store a CV, replacing any earlier version of it."""
        self.db.delete(where={"candidate_id": candidate_id})
        chunks = self.splitter.split_text(text)
        if chunks:
            self.db.add_texts(
                chunks,
                metadatas=[{"candidate_id": candidate_id, "position": i} for i in range(len(chunks))],
                ids=[f"{candidate_id}:{i}" for i in range(len(chunks))],
            )
        return len(chunks)

    def search(self, candidate_id: str, query: str, k: int = 2) -> list[str]:
        hits = self.db.similarity_search(query, k=k, filter={"candidate_id": candidate_id})
        return [hit.page_content for hit in hits]

    def context_for(self, candidate_id: str, text: str, job: str) -> str:
        """The whole CV if it fits, otherwise the parts most relevant to the job, in their original order."""
        if len(text) <= config.MAX_CONTEXT_CHARS:
            return text
        k = config.MAX_CONTEXT_CHARS // 1000
        hits = self.db.similarity_search(job, k=k, filter={"candidate_id": candidate_id})
        hits.sort(key=lambda hit: hit.metadata["position"])
        return "\n...\n".join(hit.page_content for hit in hits)


def mentions(skill: str, text: str) -> bool:
    """True if the skill appears as its own word: "Java" does not match "JavaScript"."""
    return re.search(rf"(?<![\w+#]){re.escape(skill.strip())}(?![\w+#])", text, re.IGNORECASE) is not None


def confirm_missing(skills: list[str], candidate_id: str, text: str, store: ResumeStore, agents) -> list[str]:
    """Drop skills from the missing list if the CV does show them.

    An exact mention settles it. Otherwise the closest parts of the CV go to the model,
    which can spot a skill described in other words.
    """
    missing = []
    for skill in skills:
        if mentions(skill, text):
            continue
        excerpt = "\n...\n".join(store.search(candidate_id, skill))
        if not excerpt or not agents.shows_skill(skill, excerpt):
            missing.append(skill)
    return missing
