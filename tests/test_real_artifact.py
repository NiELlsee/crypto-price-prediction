"""Проверка опубликованной модели и примера на реальных рыночных признаках."""

from math import isclose

from fastapi.testclient import TestClient

from service.config import ROOT, Settings
from service.main import create_app
from service.model import ModelArtifact
from service.schemas import ForwardRequest


def test_published_model_inference(settings: Settings) -> None:
    settings.model_path = ROOT / "models/service_model.json"
    artifact = ModelArtifact.load(settings.model_path)
    sample = ForwardRequest.model_validate_json(
        (ROOT / "examples/forward.json").read_text(encoding="utf-8")
    )
    expected_return, expected_vol = artifact.predict(sample)
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/models").json()["version"] == artifact.version
        response = client.post("/forward", json=sample.model_dump(mode="json"))
        assert response.status_code == 201
        result = response.json()
        assert isclose(result["return_1d"], expected_return)
        assert isclose(result["volatility_7d"], expected_vol)
        assert result["model_version"] == artifact.version
        saved = client.get(f"/history/{result['id']}")
        assert saved.status_code == 200
        assert saved.json() == result
