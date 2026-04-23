from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    from langchain_core.documents import Document
except ImportError:  # pragma: no cover - compatibility for older LangChain
    from langchain.schema import Document  # type: ignore

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # pragma: no cover - compatibility for older LangChain
    from langchain.text_splitter import RecursiveCharacterTextSplitter  # type: ignore


def load_knowledge_base(kb_path: str | Path) -> list[Document]:
    """Load the local JSON knowledge base into LangChain Documents."""
    path = Path(kb_path)
    if not path.exists():
        raise FileNotFoundError(f"Knowledge base not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        payload: dict[str, Any] = json.load(f)

    docs = payload.get("documents")
    if not isinstance(docs, list):
        raise ValueError(
            "Invalid knowledge base format: expected 'documents' to be a list")

    loaded_docs: list[Document] = []
    for item in docs:
        content = str(item.get("content", "")).strip()
        if not content:
            continue

        metadata = dict(item.get("metadata", {}))
        metadata.update(
            {
                "id": item.get("id"),
                "type": item.get("type"),
                "title": item.get("title"),
                "source": payload.get("source", "local_kb"),
                "version": payload.get("version", "1.0"),
            }
        )
        loaded_docs.append(Document(page_content=content, metadata=metadata))

    return loaded_docs


def split_documents(
    documents: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[Document]:
    """Split loaded documents into retrieval-friendly chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)
