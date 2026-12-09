import os
from pathlib import Path

os.environ["DOCUMIND_TEST_MODE"] = "1"

import pytest

from documind import chain
from documind.evaluate import evaluate
from documind.ingest import chunk_pages, clean_text, ingest_pdf
from documind.models import get_embeddings, get_llm
from documind.retriever import BM25, Retriever, rrf
from documind.store import Library

PDF = Path(__file__).parent.parent / "sample_docs" / "model_evaluation_notes.pdf"


@pytest.fixture()
def library():
    lib = Library(get_embeddings(), persist=False)
    _, _, chunks = ingest_pdf(PDF.read_bytes(), PDF.name)
    lib.add(chunks)
    return lib


def test_clean_text_fixes_hyphenation_and_page_numbers():
    out = clean_text("exam-\nple text\n\n\n\n12\nnext line")
    assert "example text" in out and "\n12\n" not in out


def test_ingest_keeps_page_metadata():
    doc_id, n_pages, chunks = ingest_pdf(PDF.read_bytes(), PDF.name)
    assert n_pages == 3 and len(chunks) >= 3
    assert {c.metadata["page"] for c in chunks} == {1, 2, 3}
    assert all(c.metadata["doc_id"] == doc_id and c.metadata["source"] == PDF.name for c in chunks)


def test_library_add_has_remove(library):
    doc_id = next(iter(library.documents()))
    assert library.has(doc_id) and library.count() > 0
    library.remove(doc_id)
    assert not library.has(doc_id) and library.count() == 0


def test_bm25_ranks_relevant_chunk_first(library):
    bm = BM25(library.all_chunks())
    top = bm.top("weighted absolute percentage error WAPE", 1)[0]
    assert top.metadata["page"] == 3


def test_rrf_merges_rankings(library):
    chunks = library.all_chunks()
    merged = rrf([chunks[:3], list(reversed(chunks[:3]))])
    assert {c.metadata["chunk_id"] for c in merged} == {c.metadata["chunk_id"] for c in chunks[:3]}


@pytest.mark.parametrize("mode", Retriever.MODES)
def test_retriever_modes_find_correct_page(library, mode):
    r = Retriever(library, mode=mode, top_k=3)
    pages = [d.metadata["page"] for d in r.retrieve("What is data leakage?")]
    assert 2 in pages


def test_doc_filter(library):
    ids = list(library.documents())
    assert Retriever(library, top_k=3).retrieve("recall", ids)
    assert Retriever(library, top_k=3).retrieve("recall", ["unknown-id"]) == []


def test_chain_cites_and_streams(library):
    docs = Retriever(library, top_k=3).retrieve("What does recall measure?")
    text = "".join(chain.stream_answer(get_llm(), "What does recall measure?", docs))
    assert "[S1]" in text
    assert chain.cited_sources(text, docs) == [1]
    assert chain.cited_sources("no citations here", docs) == [1, 2, 3]


def test_condense_without_history_returns_question():
    assert chain.condense_question(get_llm(), "hello?", []) == "hello?"


def test_evaluation_report_shape(library):
    items = [{"question": "What is data leakage?", "source": PDF.name, "page": 2}]
    rep = evaluate(lambda m: Retriever(library, mode=m, top_k=5), items)
    assert set(rep) == set(Retriever.MODES) and "mrr" in rep["hybrid"] and "hit@3" in rep["dense"]


def test_app_starts():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=60).run()
    assert not at.exception
