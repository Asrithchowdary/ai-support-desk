import logging

import httpx

from ai_support_desk.settings import env

log = logging.getLogger(__name__)


class LLMError(Exception):
    """No provider could answer."""


def _openai_style(base_url: str, api_key: str, model: str, system: str, user: str, timeout: float) -> str:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    r = httpx.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers=headers,
        json={
            "model": model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def _ollama(system: str, user: str) -> str:
    base = env("OLLAMA_URL", "http://localhost:11434")
    return _openai_style(f"{base}/v1", "", env("OLLAMA_MODEL", "qwen2.5:3b"), system, user, timeout=180)


def _anthropic(system: str, user: str) -> str:
    key = env("ANTHROPIC_API_KEY")
    if not key:
        raise LLMError("ANTHROPIC_API_KEY is not set")
    r = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
        json={
            "model": env("ANTHROPIC_MODEL", "claude-haiku-5-5"),
            "max_tokens": 1024,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        },
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["content"][0]["text"].strip()


def _openai_compatible(system: str, user: str) -> str:
    base, model = env("OPENAI_COMPAT_BASE_URL"), env("OPENAI_COMPAT_MODEL")
    if not (base and model):
        raise LLMError("OPENAI_COMPAT_BASE_URL and OPENAI_COMPAT_MODEL are not set")
    return _openai_style(base, env("OPENAI_COMPAT_API_KEY"), model, system, user, timeout=60)


PROVIDERS = {"ollama": _ollama, "anthropic": _anthropic, "openai_compatible": _openai_compatible}

# Failures we expect from a provider: network or HTTP errors, a bad URL, a missing key,
# or a reply in an unexpected shape. Anything else is a bug and should not be hidden.
PROVIDER_ERRORS = (httpx.HTTPError, httpx.InvalidURL, LLMError, KeyError, IndexError, TypeError, ValueError)


def provider_order() -> list[str]:
    names = env("LLM_PROVIDERS", "ollama,anthropic,openai_compatible").split(",")
    return [n.strip() for n in names if n.strip() in PROVIDERS]


def complete(system: str, user: str) -> str:
    """Try each configured provider in order and return the first non-empty answer."""
    problems = []
    for name in provider_order():
        try:
            answer = PROVIDERS[name](system, user)
        except PROVIDER_ERRORS as exc:  # try the next provider
            log.warning("LLM provider %s failed: %s", name, type(exc).__name__)
            problems.append(f"{name}: {type(exc).__name__}")
            continue
        if answer:
            return answer
        problems.append(f"{name}: empty answer")
    raise LLMError("; ".join(problems) or "no LLM provider configured")