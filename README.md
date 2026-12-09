# DocuMind: Multi-PDF Research Assistant (RAG)

Chat with several PDFs at once and get answers with **page-level citations**, running fully on your own machine (Ollama + Llama 3.2, MiniLM embeddings, ChromaDB). No API keys, no data leaves your laptop.

## Highlights

- **Multi-document library:** index many PDFs, tick which ones to search, remove any of them at any time. Files are identified by a content hash, so the same PDF is never indexed twice.
- **Hybrid retrieval:** dense vector search (ChromaDB + MiniLM) combined with a from-scratch BM25 keyword search through **Reciprocal Rank Fusion**, so both meaning and exact terms (names, acronyms, numbers) are matched.
- **Cited answers:** the model must cite its sources as `[S1]`, `[S2]`; the UI turns them into file and page chips, with the exact excerpts one click away.
- **Follow-up questions:** a follow-up such as "how do I avoid it?" is rewritten into a standalone question using the chat history before searching.
- **Streaming answers** and friendly errors if Ollama is not running.
- **Document briefs, suggested questions and chat export** to Markdown.
- **Built-in retrieval evaluation** (Hit@k and MRR) to compare dense, keyword and hybrid retrieval on your own question set.

## Architecture

```
PDF upload -> pypdf extraction -> text cleaning -> page-aware chunking (metadata: file, page)
                                                        |
                                              MiniLM embeddings -> ChromaDB
                                                        |
question -> (rewrite using chat history) -> dense search + BM25 search -> RRF fusion -> top-k excerpts
                                                        |
                       prompt with numbered excerpts -> Llama 3.2 (Ollama) -> streamed answer + citations
```

## Tech stack

Python, Streamlit, LangChain (prompts, LCEL chains, text splitters, Chroma / HuggingFace / Ollama integrations), ChromaDB, sentence-transformers (`all-MiniLM-L6-v2`), Ollama (`llama3.2`), pypdf.

## Project structure

```
documind/
├── app.py                 # Streamlit interface
├── documind/
│   ├── config.py          # settings (models, chunk size, top-k)
│   ├── ingest.py          # PDF reading, cleaning, page-aware chunking
│   ├── store.py           # ChromaDB library (add, remove, filter by document)
│   ├── retriever.py       # BM25 + dense search + Reciprocal Rank Fusion
│   ├── chain.py           # prompts: cited answers, follow-up rewriting, briefs, suggestions
│   ├── evaluate.py        # Hit@k / MRR retrieval evaluation
│   ├── export.py          # chat to Markdown
│   └── models.py          # embedding and LLM factories
├── eval/questions.example.json
├── sample_docs/model_evaluation_notes.pdf
├── tests/test_pipeline.py
└── .streamlit/config.toml # theme
```

## Quick start (Windows)

1. Install [Ollama](https://ollama.com), then pull the model once:
   ```
   ollama pull llama3.2
   ```
2. Set up the project:
   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Run it (the first start downloads the MiniLM embedding model, about 90 MB):
   ```
   streamlit run app.py
   ```
4. Upload one or more PDFs in the sidebar and start asking questions. The `sample_docs/` folder has a PDF to try.

Indexed documents are stored in `.chroma/` and are still there the next time you start the app.

## Evaluate the retrieval

Write a small JSON file of questions with the source file and page where each answer lives (see `eval/questions.example.json`), then run:

```
python -m documind.evaluate --pdf sample_docs/model_evaluation_notes.pdf --questions eval/questions.example.json
```

It prints Hit@1/3/5 and MRR for `dense`, `keyword` and `hybrid` retrieval. Use your own documents and questions for meaningful numbers, then record them here:

| mode | hit@1 | hit@3 | hit@5 | mrr |
|---|---|---|---|---|
| dense | | | | |
| keyword | | | | |
| hybrid | | | | |

## Tests

```
pip install pytest
python -m pytest -q tests
```

The tests cover cleaning, chunk metadata, the library, BM25, rank fusion, retrieval modes, citations and the app start-up. They run offline using lightweight stand-ins for the embedding model and the LLM (enabled with `DOCUMIND_TEST_MODE=1`, set automatically by the tests).

## Limitations

- Works on text-based PDFs. Scanned PDFs need OCR, which is not included.
- Answer quality depends on the local Llama 3.2 model; small models can occasionally miss or over-trim details, which is why every answer shows its source excerpts.
- Tables and multi-column layouts may be extracted in a scrambled order by the PDF reader.

## Possible improvements

OCR for scanned PDFs, a cross-encoder reranker, conversation export to PDF, and Docker packaging.
