"""ChromaDB-backed document library."""
import uuid
from typing import Dict, List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document

from .config import SETTINGS


class Library:
    def __init__(self, embeddings, settings=SETTINGS, persist: bool = True):
        self.settings = settings
        kwargs = dict(collection_name=settings.collection if persist else f"tmp_{uuid.uuid4().hex[:8]}",
                      embedding_function=embeddings)
        if persist:
            kwargs["persist_directory"] = str(settings.persist_dir)
        self.db = Chroma(**kwargs)

    @staticmethod
    def _where(doc_ids: Optional[List[str]]):
        if not doc_ids:
            return None
        return {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": list(doc_ids)}}

    def has(self, doc_id: str) -> bool:
        return bool(self.db.get(where={"doc_id": doc_id}, limit=1)["ids"])

    def add(self, chunks: List[Document]) -> None:
        for i in range(0, len(chunks), 64):                      # batch to keep memory low
            batch = chunks[i:i + 64]
            self.db.add_documents(batch, ids=[c.metadata["chunk_id"] for c in batch])

    def remove(self, doc_id: str) -> None:
        self.db.delete(where={"doc_id": doc_id})

    def clear(self) -> None:
        ids = self.db.get()["ids"]
        if ids:
            self.db.delete(ids=ids)

    def count(self) -> int:
        return len(self.db.get(include=[])["ids"])

    def all_chunks(self, doc_ids: Optional[List[str]] = None) -> List[Document]:
        res = self.db.get(where=self._where(doc_ids), include=["documents", "metadatas"])
        docs = [Document(page_content=t, metadata=m) for t, m in zip(res["documents"], res["metadatas"])]
        return sorted(docs, key=lambda d: d.metadata["chunk_id"])

    def documents(self) -> Dict[str, dict]:
        """doc_id -> {source, pages, chunks}"""
        info: Dict[str, dict] = {}
        for m in self.db.get(include=["metadatas"])["metadatas"]:
            d = info.setdefault(m["doc_id"], {"source": m["source"], "pages": 0, "chunks": 0})
            d["pages"] = max(d["pages"], m["page"])
            d["chunks"] += 1
        return info

    def dense(self, query: str, k: int, doc_ids: Optional[List[str]] = None) -> List[Document]:
        return self.db.similarity_search(query, k=k, filter=self._where(doc_ids))
