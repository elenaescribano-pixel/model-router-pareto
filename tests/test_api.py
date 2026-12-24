import pytest

from tests.conftest import ALLOWED_ORIGIN


def test_health_and_dashboard(client):
    assert client.get("/health").json() == {"status": "ok"}
    page = client.get("/")
    assert page.status_code == 200
    assert "Quality against cost" in page.text


def test_summary_discloses_assumed_frontier(client):
    body = client.get("/api/summary").json()
    assert body["tasks"] == 40
    provenance = {model["id"]: model["provenance"] for model in body["models"]}
    assert body["frontier_is_assumed"] == (provenance[body["frontier"]] == "assumed")


def test_policies_follow_the_threshold(client):
    body = client.get("/api/policies", params={"threshold": 0}).json()
    assert [p["id"] for p in body["policies"]] == [
        "always_frontier",
        "always_small",
        "heuristic",
        "ml_confidence",
    ]
    assert body["policies"][3]["metrics"]["small_share"] == 1


@pytest.mark.parametrize(
    "path",
    [
        "/api/policies?threshold=1.5",
        "/api/simulate?small_share=-0.1",
        "/api/simulate?small_share=x",
    ],
)
def test_out_of_range_input_is_rejected(client, path):
    assert client.get(path).status_code == 422


def test_simulate_returns_both_strategies(client):
    body = client.get("/api/simulate", params={"small_share": 0.7}).json()
    assert body["random"]["small_share"] == body["guided"]["small_share"] == 0.7


def test_sweep_covers_the_full_range(client):
    thresholds = [point["threshold"] for point in client.get("/api/sweep").json()]
    assert (thresholds[0], thresholds[-1]) == (0, 1)


def test_task_filters(client):
    rows = client.get("/api/tasks", params={"category": "policy_qa", "only_failures": True}).json()
    assert rows
    assert all(row["category"] == "policy_qa" and not row["small"]["passed"] for row in rows)
    assert len(client.get("/api/tasks").json()) == 40


def test_route_returns_a_decision_from_both_routers(client):
    body = client.post(
        "/api/route", json={"prompt": "Return the invoice number.", "threshold": 0}
    ).json()
    assert body["ml_target"] == "qwen2.5-1.5b-local"
    assert 0 <= body["ml_confidence"] <= 1
    assert client.post("/api/route", json={"prompt": ""}).status_code == 422


def test_scenario_lifecycle(client):
    created = client.post("/api/scenarios", json={"name": "Budget case", "small_share": 0.7})
    assert created.status_code == 201
    scenario_id = created.json()["id"]
    assert [row["name"] for row in client.get("/api/scenarios").json()] == ["Budget case"]
    assert client.delete(f"/api/scenarios/{scenario_id}").status_code == 204
    assert client.delete(f"/api/scenarios/{scenario_id}").status_code == 404


def test_cors_allows_only_configured_origins(client):
    allowed = client.get("/api/sweep", headers={"Origin": ALLOWED_ORIGIN})
    assert allowed.headers["access-control-allow-origin"] == ALLOWED_ORIGIN
    blocked = client.get("/api/sweep", headers={"Origin": "http://evil.test"})
    assert "access-control-allow-origin" not in blocked.headers


def test_cors_preflight(client):
    headers = {
        "Origin": ALLOWED_ORIGIN,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "Content-Type",
    }
    response = client.options("/api/route", headers=headers)
    assert response.status_code == 200
    assert "POST" in response.headers["access-control-allow-methods"]
    headers["Access-Control-Request-Method"] = "PUT"
    assert client.options("/api/route", headers=headers).status_code == 400
