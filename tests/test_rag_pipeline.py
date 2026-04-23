from __future__ import annotations

from pathlib import Path

from rag.loader import load_knowledge_base, split_documents
from rag.retriever import RAGRetriever


class _FakeRetriever:
    def __init__(self, docs):
        self.docs = docs

    def get_relevant_documents(self, query: str):
        return self.docs


class _FakeVectorStore:
    def __init__(self, docs):
        self.docs = docs

    def as_retriever(self, search_kwargs: dict):
        return _FakeRetriever(self.docs)


class _FakeEmbeddings:
    def __init__(self, model_name: str):
        self.model_name = model_name


def test_loader_reads_kb_documents() -> None:
    kb_path = Path("data/autostream_kb.json")

    docs = load_knowledge_base(kb_path)

    assert len(docs) == 4
    assert docs[0].metadata["type"] in {"plan", "policy"}


def test_split_documents_produces_chunks() -> None:
    kb_path = Path("data/autostream_kb.json")
    docs = load_knowledge_base(kb_path)

    chunks = split_documents(docs, chunk_size=80, chunk_overlap=10)

    assert len(chunks) >= len(docs)
    assert all(chunk.page_content for chunk in chunks)


def test_retriever_returns_top_chunks(monkeypatch) -> None:
    fake_docs = load_knowledge_base(Path("data/autostream_kb.json"))[:2]

    def _fake_build_vectorstore(self):
        return _FakeVectorStore(fake_docs)

    monkeypatch.setattr("rag.retriever.HuggingFaceEmbeddings", _FakeEmbeddings)
    monkeypatch.setattr(RAGRetriever, "_build_vectorstore",
                        _fake_build_vectorstore)

    retriever = RAGRetriever(
        kb_path="data/autostream_kb.json", backend="faiss")
    result = retriever.retrieve("What is Pro plan?", top_k=2)

    assert len(result) == 2
    assert result[0].metadata.get("title")
