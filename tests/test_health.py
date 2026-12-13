from fastapi.testclient import TestClient

from ai_support_desk.api import app

client = TestClient(app)

def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() =={"status": "ok"}