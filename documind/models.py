import os

from .config import SETTINGS


def test_mode() -> bool:
    return os.environ.get("DOCUMIND_TEST_MODE") == "1"


def get_embeddings(settings=SETTINGS):
    if test_mode():
        from .testing import HashingEmbeddings
        return HashingEmbeddings()
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )


def get_llm(settings=SETTINGS, temperature=None):
    if test_mode():
        from .testing import make_echo_llm
        return make_echo_llm()
    from langchain_ollama import ChatOllama
    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_url,
        temperature=settings.temperature if temperature is None else temperature,
    )
