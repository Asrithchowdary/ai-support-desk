import httpx
import pytest

from ai_support_desk import llm


def broken(system, user):
    raise httpx.ConnectError("down")


def test_complete_falls_back_to_the_next_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDERS", "a,b")
    monkeypatch.setitem(llm.PROVIDERS, "a", broken)
    monkeypatch.setitem(llm.PROVIDERS, "b", lambda system, user: "ok")
    assert llm.complete("s", "u") == "ok"


def test_complete_raises_when_every_provider_fails(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDERS", "a")
    monkeypatch.setitem(llm.PROVIDERS, "a", broken)
    with pytest.raises(llm.LLMError):
        llm.complete("s", "u")


def test_a_bug_in_a_provider_is_not_hidden(monkeypatch):
    def buggy(system, user):
        raise NameError("a real bug")

    monkeypatch.setenv("LLM_PROVIDERS", "a")
    monkeypatch.setitem(llm.PROVIDERS, "a", buggy)
    with pytest.raises(NameError):
        llm.complete("s", "u")


def test_complete_with_no_providers_raises(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDERS", "")
    with pytest.raises(llm.LLMError):
        llm.complete("s", "u")


def test_anthropic_needs_a_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(llm.LLMError):
        llm._anthropic("s", "u")