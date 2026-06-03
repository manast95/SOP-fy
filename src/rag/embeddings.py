"""Embedding model factory — returns a provider-agnostic Embeddings object."""

from __future__ import annotations

import os
from typing import Any

from langchain_core.embeddings import Embeddings

from src.utils.logging import get_logger

logger = get_logger(__name__)


def _maybe_disable_hf_ssl() -> None:
    """Disable SSL verification for HuggingFace Hub downloads when requested.

    Set HF_HUB_DISABLE_SSL_VERIFY=1 in .env on corporate networks that use a
    TLS-inspecting proxy (e.g. Zscaler) whose CA cert fails Python 3.14's
    stricter RFC-5280 Basic-Constraints check.  Only affects HuggingFace Hub
    HTTP calls — not the rest of the application.
    """
    if os.getenv("HF_HUB_DISABLE_SSL_VERIFY", "").lower() not in ("1", "true", "yes"):
        return

    try:
        import httpx
        from huggingface_hub.utils._http import set_async_client_factory, set_client_factory

        set_client_factory(lambda: httpx.Client(verify=False))
        set_async_client_factory(lambda: httpx.AsyncClient(verify=False))
        logger.warning(
            "HF Hub SSL verification disabled (HF_HUB_DISABLE_SSL_VERIFY=1). "
            "Only use this on trusted corporate networks."
        )
    except Exception as exc:
        logger.warning("Could not configure HF Hub SSL bypass: %s", exc)


def get_embedder(config: dict[str, Any]) -> Embeddings:
    """Return a LangChain Embeddings instance based on config.

    Args:
        config: The 'embeddings' section of config.yaml.
                Expected keys: provider ('local' | 'openai'), model.

    Returns:
        HuggingFaceEmbeddings for provider='local' (runs on CPU, free),
        OpenAIEmbeddings for provider='openai'.
    """
    provider = config.get("provider", "local")
    model = config.get("model", "BAAI/bge-small-en-v1.5")

    if provider == "local":
        _maybe_disable_hf_ssl()
        from langchain_huggingface import HuggingFaceEmbeddings

        logger.info("Loading local embedder: %s (device=cpu)", model)
        return HuggingFaceEmbeddings(
            model_name=model,
            model_kwargs={"device": "cpu"},
            # normalize_embeddings=True ensures cosine similarity is well-behaved
            # for BGE models (they are trained with normalized vectors).
            encode_kwargs={"normalize_embeddings": True},
        )

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        logger.info("Using OpenAI embedder: %s", model)
        return OpenAIEmbeddings(model=model)

    raise ValueError(
        f"Unknown embeddings provider: {provider!r}. Choose 'local' or 'openai'."
    )
