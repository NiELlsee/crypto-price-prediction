from math import isclose

from fastapi.testclient import TestClient

from service.config import Settings
from service.main import create_app
from service.model import ModelArtifact
from service.schemas import ForwardRequest


def test_info_and_health(client: TestClient) -> None:
    assert client.get("/info").json()["symbol"] == "SOLUSDT"
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/models").json()["version"] == "synthetic-test"
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_validation(client: TestClient, body: dict) -> None:
    assert client.post("/forward", json={}).status_code == 422
    body["past_rms_30"] = -0.02
    assert client.post("/forward", json=body).status_code == 422
    assert client.get("/history?limit=0").status_code == 422


def test_prediction_persistence_and_filters(
    client: TestClient, body: dict, artifact: ModelArtifact,
) -> None:
    expected_return, expected_vol = artifact.predict(ForwardRequest.model_validate(body))
    response = client.post("/forward", json=body)
    assert response.status_code == 201
    result = response.json()
    assert isclose(result["return_1d"], expected_return)
    assert isclose(result["volatility_7d"], expected_vol)
    assert result["volatility_7d"] > 0
    body["as_of"] = "2026-11-03"
    assert client.post("/forward", json=body).status_code == 201
    history = client.get("/history?limit=1&offset=1").json()
    assert history["total"] == 2 and history["items"][0]["id"] == result["id"]
    filtered = client.get("/history?from_date=2026-11-02&to_date=2026-11-02").json()
    assert filtered["total"] == 1
    assert client.get("/history?model_version=absent").json()["total"] == 0
    assert client.get(f"/history/{result['id']}").json()["id"] == result["id"]
    assert client.get("/history/999").status_code == 404
    assert client.get("/history?from_date=2026-11-03&to_date=2026-11-02").status_code == 400


def test_auth_and_delete(client: TestClient, body: dict) -> None:
    assert client.post("/forward", json=body).status_code == 201
    assert client.delete("/history").status_code == 401
    assert client.delete("/history", headers={"Authorization": "Bearer bad"}).status_code == 401
    assert client.get("/history").json()["total"] == 1
    assert client.post("/token", json={"username": "test-admin", "password": "bad"}).status_code == 401
    login = client.post("/token", json={"username": "test-admin", "password": "test-only-password"})
    assert login.status_code == 200
    token = login.json()["access_token"]
    response = client.delete("/history", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200 and response.json()["deleted"] == 1
    assert client.get("/history").json()["total"] == 0


def test_training_cutoff(client: TestClient, body: dict) -> None:
    body["as_of"] = "2025-01-01"
    assert client.post("/forward", json=body).status_code == 400


def test_missing_model(settings: Settings, body: dict) -> None:
    settings.model_path = settings.model_path.with_name("missing.json")
    with TestClient(create_app(settings)) as client:
        assert client.get("/info").status_code == 200
        assert client.get("/health").status_code == 503
        assert client.post("/forward", json=body).status_code == 503
