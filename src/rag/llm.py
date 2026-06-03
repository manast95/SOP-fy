"""LLM provider abstraction — one interface regardless of backend."""

from __future__ import annotations

import os
from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)


class LLMProvider:
    """Thin wrapper around a LangChain chat model exposing .generate()."""

    def __init__(self, chat_model: Any) -> None:
        self._model = chat_model

    def generate(self, system: str, messages: list[dict[str, str]]) -> str:
        """Generate a completion.

        Args:
            system: System prompt string.
            messages: List of {role, content} dicts (roles: 'user' | 'assistant').

        Returns:
            Generated text string.
        """
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        lc_messages = [SystemMessage(content=system)]
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "user":
                lc_messages.append(HumanMessage(content=content))
            elif role == "assistant":
                lc_messages.append(AIMessage(content=content))

        response = self._model.invoke(lc_messages)
        return response.content


def get_llm(config: dict[str, Any]) -> LLMProvider:
    """Return an LLMProvider configured from the 'llm' config section.

    Args:
        config: The 'llm' section of config.yaml
                (keys: provider, model, temperature).

    Returns:
        An LLMProvider backed by Claude, OpenAI, Gemini, or Ollama.
    """
    provider = config.get("provider", "claude")
    temperature = float(config.get("temperature", 0.1))

    if provider == "claude":
        from langchain_anthropic import ChatAnthropic

        model = config.get("model") or "claude-sonnet-4-6"
        logger.info("Using Claude LLM: %s", model)
        return LLMProvider(
            ChatAnthropic(model=model, temperature=temperature, max_tokens=2048)
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        model = config.get("model") or "gpt-4o-mini"
        logger.info("Using OpenAI LLM: %s", model)
        return LLMProvider(ChatOpenAI(model=model, temperature=temperature))

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = config.get("model") or "gemini-2.5-flash-lite"
        logger.info("Using Gemini LLM: %s", model)
        return LLMProvider(
            ChatGoogleGenerativeAI(model=model, temperature=temperature)
        )

    if provider == "ollama":
        from langchain_community.chat_models import ChatOllama

        model = config.get("model") or "llama3"
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        logger.info("Using Ollama LLM: %s @ %s", model, base_url)
        return LLMProvider(
            ChatOllama(model=model, temperature=temperature, base_url=base_url)
        )

    raise ValueError(
        f"Unknown LLM provider: {provider!r}. "
        "Choose 'claude', 'openai', 'gemini', or 'ollama'."
    )
