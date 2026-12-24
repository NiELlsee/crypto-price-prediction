from datetime import datetime, timedelta, timezone
from math import isclose

import jwt
from fastapi.testclient import TestClient

from service.auth import ISSUER
from service.config import Settings
from service.main import create_app
from service.model import ModelArtifact
from service.schemas import ForwardRequest


def test_info_and_health(client: TestClient) -> None:
    response = client.get("/info")
    assert response.status_code == 200
    assert response.json()["symbol"] == "SOLUSDT"
    assert response.json()["description"]
    assert response.json()["model_ready"] is True
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/models").json()["version"] == "synthetic-test"
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_validation(client: TestClient, body: dict) -> None:
    assert client.post("/forward", json={}).status_code == 422
    body["past_rms_30"] = -0.02
    assert client.post("/forward", json=body).status_code == 422
    for query in ("limit=0", "limit=-1", "offset=-1"):
        assert client.get(f"/history?{query}").status_code == 422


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


def test_consecutive_filtered_pages(client: TestClient, body: dict) -> None:
    matching_ids = []
    # Четыре подходящих записи и одна более новая, которую фильтр исключает.
    for day in ("2026-11-02", "2026-11-03", "2026-11-02", "2026-11-03", "2026-11-04"):
        response = client.post("/forward", json={**body, "as_of": day})
        assert response.status_code == 201
        if day != "2026-11-04":
            matching_ids.append(response.json()["id"])

    common = {"to_date": "2026-11-03", "model_version": "synthetic-test", "limit": 2}
    pages = []
    for offset in (0, 2):
        response = client.get("/history", params={**common, "offset": offset})
        assert response.status_code == 200
        page = response.json()
        assert page["total"] == 4 and len(page["items"]) == 2
        pages.extend(item["id"] for item in page["items"])
    assert pages == sorted(matching_ids, reverse=True)
    assert len(set(pages)) == 4
    assert client.get("/history", params={**common, "offset": 4}).json()["items"] == []
    empty = client.get("/history", params={"model_version": "no-such-model"}).json()
    assert empty["total"] == 0 and empty["items"] == []


def test_jwt_and_changes_survive_restart(settings: Settings, body: dict) -> None:
    # Первый экземпляр приложения записывает прогноз.
    with TestClient(create_app(settings)) as client:
        response = client.post("/forward", json=body)
        assert response.status_code == 201
        saved = response.json()

    # Новый экземпляр с той же БД должен видеть прогноз после перезапуска.
    with TestClient(create_app(settings)) as client:
        before = client.get("/history").json()
        assert before["total"] == 1 and before["items"] == [saved]
        now = datetime.now(timezone.utc)
        claims = {
            "sub": settings.admin_username, "iss": ISSUER,
            "iat": now - timedelta(minutes=2), "exp": now - timedelta(minutes=1),
        }
        secret = settings.jwt_secret.get_secret_value()
        expired = jwt.encode(claims, secret, algorithm="HS256")
        wrong_signature = jwt.encode(
            {**claims, "exp": now + timedelta(minutes=5)},
            "different-test-secret-" * 3, algorithm="HS256",
        )
        for headers in ({}, {"Authorization": "Bearer bad"},
                        {"Authorization": f"Bearer {expired}"},
                        {"Authorization": f"Bearer {wrong_signature}"}):
            assert client.delete("/history", headers=headers).status_code == 401
            assert client.get("/history").json() == before

        login = client.post("/token", json={
            "username": settings.admin_username,
            "password": settings.admin_password.get_secret_value(),
        })
        assert login.status_code == 200
        token = login.json()["access_token"]
        payload = jwt.decode(token, secret, algorithms=["HS256"], issuer=ISSUER)
        assert payload["sub"] == settings.admin_username
        assert payload["exp"] - payload["iat"] == settings.token_ttl_minutes * 60
        response = client.delete("/history", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 200 and response.json() == {"deleted": 1}
        assert client.get("/history").json()["items"] == []

    # После следующего перезапуска запись не появляется снова.
    with TestClient(create_app(settings)) as client:
        history = client.get("/history").json()
        assert history["total"] == 0 and history["items"] == []
        assert client.get(f"/history/{saved['id']}").status_code == 404
