"""Smoke test: every contract endpoint answers with the right shape (stub data)."""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from api.alerts import Broker
from api.main import app
from core.config import ROOT

client = TestClient(app, headers={"X-Operator-Token": "test-token"})
FIRE = [{"lat": 36.65, "lon": 4.10}, {"lat": 36.652, "lon": 4.104}]


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setenv("OPERATOR_TOKEN", "test-token")
    assert client.post("/reset").status_code == 200


def test_health_and_static():
    assert client.get("/health").json()["ok"] is True
    # The React dashboard is served only once built (`make dashboard-build`); CI's Python job has no build.
    built = (ROOT / "dashboard" / "dist" / "index.html").exists()
    assert client.get("/dashboard/").status_code == (200 if built else 404)
    assert client.get("/alert/").status_code == 200


def test_predict_villages_alerts_flow():
    r = client.post("/predict", json={"burning": FIRE, "time": "2021-08-09T12:00:00Z",
                                      "observed_at": "2021-08-09T11:13:00Z",
                                      "wind": {"speed_kmh": 45, "from_deg": 270}})
    assert r.status_code == 200, r.text
    p = r.json()
    assert p["model"] == "B" and p["data_age_min"] == 47 and p["embers_applied"] is True
    assert {f["properties"]["horizon_min"] for f in p["zones"]["features"]} == {60, 120}
    assert all(c["arrival_min"] <= 120 for c in p["cells"])

    v = client.get("/villages/at-risk", params={"fire_id": p["fire_id"]}).json()
    assert v["villages"], "stub villages expected around the fire"
    first = v["villages"][0]
    assert first["status"] in {"safe", "get_ready", "leave_now"}
    assert set(first) >= {"id", "name", "lat", "lon", "minutes_left", "status", "leave_toward"}

    flags = client.get("/alerts").json()
    assert flags, "pending flags expected for villages under 120 min"
    assert all(a["status"] == "pending" and a["source"] == "ai_spread" for a in flags)
    assert "en" in flags[0]["texts"]
    assert client.get("/health").json()["pending_alerts"] == len(flags)
    s = client.post(f"/alerts/{flags[0]['id']}/approve").json()
    assert s["status"] == "sent" and s["approved_at"]
    c = client.post(f"/alerts/{flags[0]['id']}/cancel").json()
    assert c["status"] == "cancelled"
    m = client.post("/alerts", json={"village_id": first["id"], "level": "leave_now"})
    assert m.status_code == 200 and m.json()["source"] == "manual"


def test_point_start_and_scope():
    r = client.post("/predict", json={"burning": [{"lat": 36.5, "lon": 3.0}], "model": "C"})
    assert r.json()["model"] == "B" and r.json()["fallback_reason"]   # fail-safe to B
    assert client.post("/predict", json={"burning": [{"lat": 30.0, "lon": 3.0}]}).status_code == 422
    for lat, lon in [(36.8, 10.2), (35.0, -5.0), (38.5, 4.0)]:          # Tunisia, Morocco, at sea (#14)
        assert client.post("/predict", json={"burning": [{"lat": lat, "lon": lon}]}).status_code == 422


@pytest.mark.parametrize("polygon", [{"type": "Polygon"}, {"type": "Nope", "coordinates": []},
                                     {"type": "Polygon", "coordinates": [[[4.1, 36.6]]]}, {"type": "Polygon", "coordinates": []}])
def test_bad_polygon_is_422(polygon):                                     # (#13)
    assert client.post("/predict", json={"polygon": polygon}).status_code == 422


def test_model_c_busy_falls_back_at_once(monkeypatch):                   # (#8)
    import threading

    from api import predictor
    slots = threading.BoundedSemaphore(1)
    slots.acquire()                                                        # a hung run holds the only worker
    monkeypatch.setattr(predictor, "_c_slots", slots)
    p = client.post("/predict", json={"burning": FIRE, "model": "C"}).json()
    assert p["model"] == "B" and "busy" in p["fallback_reason"]


def test_health_with_empty_replay_file(monkeypatch):                     # (#12)
    from api import replay
    monkeypatch.setattr(replay, "list_fires", lambda: [])
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["replay"] == "stub"


def test_phone_filter_matches_escaped_village_id():                      # (#11)
    from api.alerts import sse_message
    vid = 'stub:é"1'
    needle = f'"village_id": {json.dumps(vid)}'
    assert needle in sse_message("alert", {"id": "al_1", "village_id": vid})
    assert needle not in sse_message("alert", {"id": "al_2", "village_id": "other"})


def test_replay_and_scoreboard():
    fires = client.get("/replay").json()
    passes = client.get(f"/replay/{fires[0]['fire_id']}").json()["passes"]
    assert passes and passes[0]["burning"]
    assert "status" in client.get("/scoreboard").json() or "fires" in client.get("/scoreboard").json()


def test_broker_fanout():
    async def run():
        b = Broker()
        q = b.subscribe()
        b.publish("alert", {"id": "al_0001"})
        msg = await asyncio.wait_for(q.get(), 1)
        assert msg.startswith("event: alert") and json.loads(msg.split("data: ")[1])["id"] == "al_0001"
    asyncio.run(run())
