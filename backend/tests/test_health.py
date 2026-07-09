from __future__ import annotations

from fastapi.testclient import TestClient

from main import app
from routers import health

client = TestClient(app)


def test_basic_health_reports_database_availability(monkeypatch):
    async def db_down():
        return False

    monkeypatch.setattr(health, "check_db_connection", db_down)

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database_available"] is False


def test_basic_health_reports_database_available_when_ping_succeeds(monkeypatch):
    async def db_up():
        return True

    monkeypatch.setattr(health, "check_db_connection", db_up)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["database_available"] is True


def test_detailed_health_reports_stack_checks_without_auth():
    response = client.get("/api/health/detailed")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"ok", "degraded", "down"}
    assert body["checks"]["model"]["loaded"] is True
    assert body["checks"]["model"]["classes"] > 0
    assert body["checks"]["model"]["inference_test_ms"] is not None
    assert isinstance(body["checks"]["database"]["connected"], bool)
    assert "ping_ms" in body["checks"]["database"]
    assert isinstance(body["checks"]["groq"]["key_configured"], bool)
    assert body["checks"]["groq"]["key_valid"] is None
    assert body["checks"]["version"] == app.version
    assert "uptime_seconds" in body["checks"]
