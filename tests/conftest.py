import pytest


@pytest.fixture(autouse=True)
def no_external_services(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDERS", "")
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)