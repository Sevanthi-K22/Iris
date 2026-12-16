
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_home_page():
    response = client.get("/")
    assert response.status_code == 200
    assert "Iris Bloom" in response.text or "Iris Flower" in response.text


def test_health_endpoint():
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_setosa_prediction():
    response = client.post(
        "/api/predict",
        json={
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2
        }
    )

    assert response.status_code == 200

    data = response.json()
    assert data["success"] is True
    assert data["prediction"] == "Iris-setosa"


def test_prediction_probabilities():
    response = client.post(
        "/api/predict",
        json={
            "sepal_length": 6.5,
            "sepal_width": 3.0,
            "petal_length": 5.5,
            "petal_width": 2.0
        }
    )

    assert response.status_code == 200

    data = response.json()
    assert data["probabilities"] is not None
    assert len(data["probabilities"]) == 3


def test_invalid_measurements():
    response = client.post(
        "/api/predict",
        json={
            "sepal_length": -5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2
        }
    )

    assert response.status_code == 422
