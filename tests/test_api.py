from fastapi.testclient import TestClient

from api.main import app


client = TestClient(app)


def valid_payload():

    return {
        "pickup_latitude": 13.05,
        "pickup_longitude": 80.22,
        "dropoff_latitude": 13.08,
        "dropoff_longitude": 80.27,
        "distance_km": 8.5,
        "hour": 18,
        "day_of_week": 4,
        "is_weekend": 0,
        "is_rush_hour": 1,
        "time_of_day": "Evening",
        "latitude_difference": 0.03,
        "longitude_difference": 0.05,
        "traffic_level": "High",
        "weather": "Rainy",
        "vehicle_type": "Bike",
    }


def test_root():

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "running"


def test_health():

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"


def test_prediction():

    response = client.post(
        "/predict",
        json=valid_payload(),
    )

    assert response.status_code == 200

    data = response.json()

    assert "predicted_eta_minutes" in data

    assert data["predicted_eta_minutes"] > 0


def test_negative_distance():

    payload = valid_payload()

    payload["distance_km"] = -5

    response = client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 422


def test_invalid_hour():

    payload = valid_payload()

    payload["hour"] = 30

    response = client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 422