"""Lightweight stand-ins used by the automated tests (DOCUMIND_TEST_MODE=1) so the
pipeline can be exercised without downloading models or running Ollama."""
import hashlib
import re

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda


class HashingEmbeddings(Embeddings):
    """Deterministic bag-of-words hashing embeddings (lexical, 256-d, L2-normalised)."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vec(self, text: str):
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        n = np.linalg.norm(v)
        return (v / n if n else v).tolist()

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def make_echo_llm():
    """A fake chat model: answers with the first source label it sees in the prompt."""
    def _respond(prompt_value):
        text = prompt_value.to_string() if hasattr(prompt_value, "to_string") else str(prompt_value)
        labels = re.findall(r"\[S\d+\]", text)
        cite = labels[0] if labels else ""
        return AIMessage(content=f"Test-mode answer based on the provided context {cite}".strip())
    return RunnableLambda(_respond)
