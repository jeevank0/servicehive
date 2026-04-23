from __future__ import annotations

from pathlib import Path
from typing import Literal

try:
    from langchain_core.documents import Document
except ImportError:  # pragma: no cover - compatibility for older LangChain
    from langchain.schema import Document  # type: ignore
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from rag.loader import load_knowledge_base, split_documents


BackendType = Literal["faiss", "chroma"]


class RAGRetriever:
    """Simple retrieval pipeline: load -> chunk -> embed -> retrieve."""

    def __init__(
        self,
        kb_path: str | Path,
        backend: BackendType = "faiss",
        persist_dir: str | Path = "./.chroma",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.kb_path = Path(kb_path)
        self.backend = backend
        self.persist_dir = Path(persist_dir)
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.vectorstore = self._build_vectorstore()

    def _build_vectorstore(self):
        documents = load_knowledge_base(self.kb_path)
        chunks = split_documents(documents)

        if not chunks:
            raise ValueError("No chunks generated from knowledge base.")

        if self.backend == "faiss":
            return FAISS.from_documents(chunks, self.embeddings)

        if self.backend == "chroma":
            try:
                from langchain_chroma import Chroma
            except ImportError as exc:
                raise ImportError(
                    "Chroma backend requires 'langchain-chroma' and 'chromadb'."
                ) from exc

            self.persist_dir.mkdir(parents=True, exist_ok=True)
            store = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                persist_directory=str(self.persist_dir),
            )
            return store

        raise ValueError("Unsupported backend. Use 'faiss' or 'chroma'.")

    def retrieve(self, query: str, top_k: int = 3) -> list[Document]:
        """Return top-k relevant chunks for a user query."""
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")

        retriever = self.vectorstore.as_retriever(search_kwargs={"k": top_k})
        return retriever.get_relevant_documents(query.strip())


if __name__ == "__main__":
    pipeline = RAGRetriever(kb_path="data/autostream_kb.json", backend="faiss")
    result = pipeline.retrieve("What does the Pro plan include?", top_k=2)

    for i, doc in enumerate(result, start=1):
        print(f"[{i}] {doc.metadata.get('title', 'Untitled')}: {doc.page_content}")
