import time
import pytest
from fastapi.testclient import TestClient

from src.app import app

def make_valid_payload(**overrides) -> dict:
    """Helper to build a complete, valid 30-feature transaction payload."""
    payload = {f"V{i}": 0.0 for i in range(1, 29)}
    payload["Time"] = 43200.0  # 12:00 PM noon
    payload["Amount"] = 49.99
    payload.update(overrides)
    return payload

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client

# 1. Health endpoint verification
def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert "model_name" in body
    assert body["val_pr_auc"] > 0.5

# 2. Valid standard transaction scoring & SHAP explanation schema
def test_score_valid_transaction_with_explain(client):
    res = client.post("/score?explain=true", json=make_valid_payload())
    assert res.status_code == 200
    body = res.json()

    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["decision"] in {"approve", "review", "block"}
    assert len(body["top_reasons"]) == 3
    for reason in body["top_reasons"]:
        assert {"feature", "description", "feature_value", "shap_impact", "direction"} <= set(reason.keys())

# 3. Negative transaction amount rejected (422 Unprocessable Entity)
def test_reject_negative_amount(client):
    res = client.post("/score", json=make_valid_payload(Amount=-15.50))
    assert res.status_code == 422

# 4. Negative elapsed time rejected (422 Unprocessable Entity)
def test_reject_negative_time(client):
    res = client.post("/score", json=make_valid_payload(Time=-100.0))
    assert res.status_code == 422

# 5. Missing required PCA feature rejected (422 Unprocessable Entity)
def test_reject_missing_pca_field(client):
    payload = make_valid_payload()
    del payload["V14"]
    res = client.post("/score", json=payload)
    assert res.status_code == 422

# 6. Missing Amount field rejected (422 Unprocessable Entity)
def test_reject_missing_amount_field(client):
    payload = make_valid_payload()
    del payload["Amount"]
    res = client.post("/score", json=payload)
    assert res.status_code == 422

# 7. Non-numeric / string value in numeric field rejected (422)
def test_reject_invalid_type(client):
    res = client.post("/score", json=make_valid_payload(Amount="not_a_number"))
    assert res.status_code == 422

# 8. Zero-dollar micro-transaction boundary ($0.00 card-testing probe)
def test_zero_amount_micro_transaction(client):
    res = client.post("/score", json=make_valid_payload(Amount=0.0, Time=10800.0))  # 3:00 AM
    assert res.status_code == 200
    body = res.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["decision"] in {"approve", "review", "block"}

# 9. Extreme outlier values (huge amount + extreme PCA spikes) handled without crashing
def test_extreme_outliers(client):
    outlier_overrides = {f"V{i}": (-35.0 if i % 2 == 0 else 35.0) for i in range(1, 29)}
    outlier_overrides["Amount"] = 250000.0
    outlier_overrides["Time"] = 172799.0

    res = client.post("/score?explain=true", json=make_valid_payload(**outlier_overrides))
    assert res.status_code == 200
    body = res.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert len(body["top_reasons"]) == 3

# 10. Single-request end-to-end API latency bound (< 50 ms)
def test_scoring_latency_under_50ms(client):
    payload = make_valid_payload(Amount=120.0)
    # Warm up once
    client.post("/score", json=payload)

    latencies_ms = []
    for _ in range(20):
        start = time.perf_counter()
        res = client.post("/score", json=payload)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        assert res.status_code == 200
        latencies_ms.append(elapsed_ms)

    avg_latency = sum(latencies_ms) / len(latencies_ms)
    assert avg_latency < 50.0, f"Average API latency {avg_latency:.2f} ms exceeded 50 ms bound"
