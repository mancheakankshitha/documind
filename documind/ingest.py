"""PDF ingestion: text extraction, cleaning and page-aware chunking."""
import hashlib
import io
import re
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from .config import SETTINGS


def file_digest(data: bytes) -> str:
    """Short content hash used as the document id (same file is never indexed twice)."""
    return hashlib.sha1(data).hexdigest()[:12]


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # re-join words split across lines
    text = re.sub(r"^\s*(page\s*)?\d+\s*(of\s*\d+)?\s*$", "", text, flags=re.I | re.M)  # bare page numbers
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_pdf(data: bytes) -> List[Tuple[int, str]]:
    """Return [(page_number, cleaned_text)] for every page that contains text."""
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if len(text) > 20:
            pages.append((i, text))
    return pages


def chunk_pages(pages, doc_id: str, source: str, settings=SETTINGS) -> List[Document]:
    """Split page by page so every chunk keeps its exact source file and page number."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks, n = [], 0
    for page_no, text in pages:
        for piece in splitter.split_text(text):
            chunks.append(Document(
                page_content=piece,
                metadata={"doc_id": doc_id, "source": source, "page": page_no,
                          "chunk_id": f"{doc_id}-{n:04d}"},
            ))
            n += 1
    return chunks


def ingest_pdf(data: bytes, filename: str, settings=SETTINGS):
    """Convenience wrapper: bytes -> (doc_id, n_pages, chunks)."""
    doc_id = file_digest(data)
    pages = read_pdf(data)
    return doc_id, len(pages), chunk_pages(pages, doc_id, filename, settings)
