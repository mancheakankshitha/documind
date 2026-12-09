"""Prompting layer: follow-up rewriting, cited answers, document briefs and suggested questions."""
import re
from typing import Iterator, List, Sequence

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are DocuMind, a careful research assistant. Answer ONLY from the numbered context excerpts.\n"
     "Rules:\n"
     "1. Cite every claim with its excerpt label, for example [S1] or [S2][S3].\n"
     "2. If the excerpts do not contain the answer, reply exactly: "
     "\"I could not find this in the uploaded documents.\"\n"
     "3. Be concise and well structured. Use bullet points for lists. Do not invent facts."),
    ("human", "Context excerpts:\n{context}\n\nQuestion: {question}"),
])

CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's latest question as one standalone question, using the chat history to resolve "
     "words like 'it', 'that' or 'they'. Return only the rewritten question."),
    ("human", "Chat history:\n{history}\n\nLatest question: {question}"),
])

BRIEF_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Summarise the document excerpts in 5 short bullet points for a busy reader. "
               "Mention only what is in the text."),
    ("human", "{context}"),
])

SUGGEST_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Write {n} specific, useful questions a reader could ask about these excerpts. "
               "Return one question per line with no numbering and no extra text."),
    ("human", "{context}"),
])


def format_context(docs: Sequence[Document]) -> str:
    return "\n\n".join(
        f"[S{i}] ({d.metadata.get('source')}, page {d.metadata.get('page')})\n{d.page_content}"
        for i, d in enumerate(docs, start=1))


def format_history(messages: List[dict], turns: int = 3) -> str:
    recent = [m for m in messages if m["role"] in ("user", "assistant")][-2 * turns:]
    return "\n".join(f"{m['role'].capitalize()}: {m['content'][:500]}" for m in recent)


def condense_question(llm, question: str, messages: List[dict]) -> str:
    history = format_history(messages)
    if not history:
        return question
    rewritten = (CONDENSE_PROMPT | llm | StrOutputParser()).invoke({"history": history, "question": question})
    return rewritten.strip().strip('"') or question


def stream_answer(llm, question: str, docs: Sequence[Document]) -> Iterator[str]:
    chain = ANSWER_PROMPT | llm | StrOutputParser()
    yield from chain.stream({"context": format_context(docs), "question": question})


def cited_sources(answer: str, docs: Sequence[Document]) -> List[int]:
    """1-based indexes of the excerpts the answer cites; falls back to all excerpts."""
    found = sorted({int(n) for n in re.findall(r"\[S(\d+)\]", answer) if 1 <= int(n) <= len(docs)})
    return found or list(range(1, len(docs) + 1))


def _spread(chunks: Sequence[Document], n: int) -> List[Document]:
    if len(chunks) <= n:
        return list(chunks)
    step = len(chunks) / n
    return [chunks[int(i * step)] for i in range(n)]


def make_brief(llm, chunks: Sequence[Document]) -> str:
    ctx = "\n\n".join(d.page_content for d in _spread(chunks, 8))
    return (BRIEF_PROMPT | llm | StrOutputParser()).invoke({"context": ctx[:6000]})


def suggest_questions(llm, chunks: Sequence[Document], n: int = 5) -> List[str]:
    ctx = "\n\n".join(d.page_content for d in _spread(chunks, 6))
    out = (SUGGEST_PROMPT | llm | StrOutputParser()).invoke({"context": ctx[:5000], "n": n})
    lines = [re.sub(r"^[\-\*\d\.\)\s]+", "", ln).strip() for ln in out.splitlines()]
    return [ln for ln in lines if ln.endswith("?")][:n]
