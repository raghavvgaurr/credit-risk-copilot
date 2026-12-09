"""One place that creates the Groq chat model, so keys and timeouts are set once."""
from functools import cache

from credit_copilot.config import LLM_MAX_RETRIES, LLM_TIMEOUT_SEC, get_secret


@cache
def get_llm(model: str):
    from langchain_groq import ChatGroq

    return ChatGroq(
        model=model,
        temperature=0,
        api_key=get_secret("GROQ_API_KEY"),
        timeout=LLM_TIMEOUT_SEC,
        max_retries=LLM_MAX_RETRIES,
    )


def ask(model: str, system: str, user: str) -> str:
    """Plain text in, plain text out. Tests pass their own function with the same signature."""
    reply = get_llm(model).invoke([("system", system), ("human", user)])
    return reply.content.strip()
