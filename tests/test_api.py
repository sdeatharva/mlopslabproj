from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    """Verify GET /health returns 200 and {'status': 'ok'}."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_valid_prediction():
    """Verify POST /predict returns 200 and a numeric prediction."""
    payload = {
        "trip_hours": 4.5,
        "distance_from_shore_km": 18.0,
        "crew": 4.0,
        "wave_height_m": 1.8,
        "water_temp_c": 28.5,
        "net_length_m": 1200.0,
        "boat": "motorised",
        "harbour": "South Jetty"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert isinstance(data["prediction"], (int, float))


def test_boundary_values_accepted():
    """Verify boundaries: net_length_m=2500 and trip_hours=1.5 are accepted."""
    payload = {
        "trip_hours": 1.5,           # Exactly minimum allowed
        "distance_from_shore_km": 10.0,
        "crew": 3.0,
        "wave_height_m": 1.2,
        "water_temp_c": 27.0,
        "net_length_m": 2500.0,      # Exactly maximum allowed
        "boat": "country_boat",
        "harbour": "North Jetty"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert "prediction" in response.json()


def test_rule_1_net_length_exceeded_rejected():
    """Client Rule 1: net_length_m above 2500 must return 422."""
    payload = {
        "trip_hours": 5.0,
        "distance_from_shore_km": 15.0,
        "crew": 4.0,
        "wave_height_m": 1.5,
        "water_temp_c": 28.0,
        "net_length_m": 2501.0,      # Exceeds limit
        "boat": "trawler",
        "harbour": "Lagoon"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_rule_2_trip_hours_too_low_rejected():
    """Client Rule 2: trip_hours below 1.5 must return 422."""
    payload = {
        "trip_hours": 1.4,           # Below minimum
        "distance_from_shore_km": 15.0,
        "crew": 4.0,
        "wave_height_m": 1.5,
        "water_temp_c": 28.0,
        "net_length_m": 1500.0,
        "boat": "trawler",
        "harbour": "Lagoon"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_missing_field_rejected():
    """Verify that omitting required fields returns 422."""
    payload = {
        "trip_hours": 4.0,
        "boat": "trawler"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422