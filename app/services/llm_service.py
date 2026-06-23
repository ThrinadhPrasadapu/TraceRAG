"""Final answer generation over the reranked contexts (stage 4).

Provider-agnostic via LangChain chat models. The provider is selected by
``LLM_PROVIDER`` (ollama | openai | anthropic); only the active provider's
package/credentials are required at runtime. The chat model is cached.
"""
from __future__ import annotations

from functools import lru_cache

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_SYSTEM_PROMPT = (
    "You are a precise assistant. Answer the user's question using ONLY the "
    "provided context passages. Cite the passage numbers you used like [1], [2]. "
    "If the answer is not contained in the context, say you don't have enough "
    "information."
)


@lru_cache(maxsize=1)
def _get_chat_model():
    provider = settings.llm_provider
    logger.info("Initializing LLM provider=%s model=%s", provider, settings.llm_model)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            api_key=settings.openai_api_key,
        )
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            api_key=settings.anthropic_api_key,
        )
    # default: ollama (local)
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        base_url=settings.ollama_base_url,
    )


class LLMService:
    def generate(self, query: str, contexts: list[dict]) -> str:
        context_block = "\n\n".join(
            f"[{i + 1}] (source: {c.get('source', '?')})\n{c['content']}"
            for i, c in enumerate(contexts)
        )
        prompt = f"Context passages:\n{context_block}\n\nQuestion: {query}\n\nAnswer:"
        model = _get_chat_model()
        messages = [("system", _SYSTEM_PROMPT), ("human", prompt)]
        response = model.invoke(messages)
        return getattr(response, "content", str(response))


@lru_cache(maxsize=1)
def get_llm_service() -> LLMService:
    return LLMService()
