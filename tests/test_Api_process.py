from fastapi.testclient import TestClient

from ai_support_desk import api
from ai_support_desk.nlp import ProcessedEmail

client = TestClient(api.app)


def test_process_email_returns_result(monkeypatch):
    fake = ProcessedEmail("es", 0.99, "I was charged twice.", "billing or refund request", 0.9, True)
    monkeypatch.setattr(api, "preprocess_email", lambda subject, body: fake)
    r = client.post("/emails/process", json={"subject": "Doble cargo", "body": "Me cobraron dos veces."})
    assert r.status_code == 200
    assert r.json()["keep"] is True
    assert r.json()["language"] == "es"


def test_process_email_rejects_empty_body():
    r = client.post("/emails/process", json={"subject": "x", "body": ""})
    assert r.status_code == 422


def test_process_email_503_without_ml_packages(monkeypatch):
    def boom(subject, body):
        raise ModuleNotFoundError("No module named 'transformers'")

    monkeypatch.setattr(api, "preprocess_email", boom)
    r = client.post("/emails/process", json={"body": "hello"})
    assert r.status_code == 503