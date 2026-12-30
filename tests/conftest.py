import pytest


@pytest.fixture(autouse=True)
def no_llm_providers(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDERS", "")