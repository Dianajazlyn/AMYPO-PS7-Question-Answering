"""Hosted LLM client using Groq's OpenAI-compatible chat API."""
from __future__ import annotations

import logging
import os
from groq import Groq

log = logging.getLogger("ps7.llm")
_client: Groq | None = None

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


class LLMUnavailable(RuntimeError):
    """Raised when the hosted language model cannot answer."""


def client() -> Groq:
    global _client
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise LLMUnavailable("GROQ_API_KEY is not configured. Add it in Streamlit Secrets.")
    if _client is None:
        _client = Groq(api_key=api_key, timeout=90, max_retries=2)
    return _client


def generate(system: str, user: str) -> str:
    try:
        response = client().chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,
            max_completion_tokens=500,
        )
        content = response.choices[0].message.content
        if not content:
            raise LLMUnavailable("The hosted model returned an empty response.")
        return content.strip()
    except LLMUnavailable:
        raise
    except Exception as exc:
        log.exception("Groq inference request failed")
        raise LLMUnavailable(f"Groq inference failed: {exc}") from exc


def warmup() -> None:
    """Optional lightweight check; avoids making a billable/limited request at startup."""
    log.info("Hosted inference configured for model %s", MODEL)


def status() -> dict:
    configured = bool(os.getenv("GROQ_API_KEY", "").strip())
    return {"reachable": configured, "model_available": configured}
