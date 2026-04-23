from __future__ import annotations

from pathlib import Path

from app.llm.provider import LLMProvider
from app.prompt_utils import load_prompt
from rag.retriever import BackendType, RAGRetriever


_QA_PROMPT_TEMPLATE = load_prompt("prompts/qa_prompt.txt")


class QAChain:
    """Grounded QA flow: retrieve relevant chunks, then answer using only that context."""

    def __init__(
        self,
        kb_path: str | Path,
        backend: BackendType = "faiss",
        llm_backend: str = "grok",
    ) -> None:
        self.retriever = RAGRetriever(kb_path=kb_path, backend=backend)
        self.llm = LLMProvider(backend=llm_backend)

    def answer(self, query: str, top_k: int = 3) -> str:
        """Return a grounded answer for the query based only on retrieved context."""
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")

        chunks = self.retriever.retrieve(query=query, top_k=top_k)
        if not chunks:
            return "I do not have enough context to answer that question."

        prompt = self._build_grounded_prompt(
            query=query.strip(), chunks=chunks)
        return self.llm.generate(prompt)

    @staticmethod
    def _build_grounded_prompt(query: str, chunks: list) -> str:
        context_blocks: list[str] = []
        for idx, doc in enumerate(chunks, start=1):
            title = doc.metadata.get("title", "Untitled")
            context_blocks.append(f"[{idx}] {title}: {doc.page_content}")

        context_text = "\n".join(context_blocks)

        return (
            _QA_PROMPT_TEMPLATE
            .replace("{context}", context_text)
            .replace("{question}", query)
        )


if __name__ == "__main__":
    chain = QAChain(kb_path="data/autostream_kb.json",
                    backend="faiss", llm_backend="grok")
    print(chain.answer("What support is available for Basic plan?"))
