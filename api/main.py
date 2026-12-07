"""FastAPI app. Contract: docs/contracts.md. Serves the dashboard at /dashboard/ and the phone alert at /alert/.

  uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""
from __future__ import annotations

import asyncio
import datetime as dt
import hmac
import itertools
import json
import logging
import os

from fastapi import Body, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from api import ai_layer, cap, detections, firms_live, impact, predictor, replay, weather
from api import scoreboard as scoreboard_file
from api.alerts import LANGS, Broker, pending_order, sse_message, store
from api.schemas import (
    Alert,
    AlertApprove,
    AlertCreate,
    AlertReject,
    AlertStatus,
    DetectionsResponse,
    HistoryResponse,
    PredictRequest,
    PredictResponse,
    VillagesResponse,
)
from core.config import ROOT, load_config

app = FastAPI(title="Wildfire early warning — northern Algeria", version="0.1.0")
FIRES: dict[str, dict] = {}          # fire_id -> latest prediction state (in memory, demo only)
_fire_ids = itertools.count(1)
log = logging.getLogger(__name__)
_dev_mode_warned = False
_background: set[asyncio.Task] = set()


@app.on_event("startup")
async def _start_firms_live() -> None:
    """Live FIRMS detections every firms_live.interval_min (#61); off without FIRMS_MAP_KEY."""
    t = asyncio.create_task(firms_live.loop())
    _background.add(t)
    t.add_done_callback(_background.discard)


LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def require_operator(request: Request, x_operator_token: str | None = Header(default=None)) -> None:
    """Write endpoints need header X-Operator-Token == env OPERATOR_TOKEN (PROGRESS D-09).

    OPERATOR_TOKEN unset or empty = dev mode: allowed from this machine only (loopback), so phones and
    other devices on the Wi-Fi cannot send or cancel alerts (#1). One warning in the log.
    """
    global _dev_mode_warned
    load_config()  # loads .env once
    expected = os.environ.get("OPERATOR_TOKEN", "")
    if not expected:
        if not _dev_mode_warned:
            log.warning("OPERATOR_TOKEN is not set: write endpoints are open to this machine only (dev mode)")
            _dev_mode_warned = True
        if (request.client.host if request.client else None) not in LOOPBACK:
            raise HTTPException(401, "OPERATOR_TOKEN is not set on the server: write calls only from the server itself")
        return
    if not x_operator_token or not hmac.compare_digest(x_operator_token.encode(), expected.encode()):
        raise HTTPException(401, "missing or wrong X-Operator-Token")


def _sse(request: Request, broker: Broker, keep=lambda msg: True, backlog=()) -> StreamingResponse:
    """Server-sent events from one broker: `hello` first, then `backlog` (catch-up), `: ping` every 15 s."""
    q = broker.subscribe()

    async def gen():
        try:
            yield "event: hello\ndata: {}\n\n"
            for msg in backlog:
                if keep(msg):
                    yield msg
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15)
                except TimeoutError:
                    yield ": ping\n\n"
                    continue
                if keep(msg):
                    yield msg
        finally:
            broker.unsubscribe(q)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _utc(t: dt.datetime | None) -> dt.datetime:
    if t is None:
        return dt.datetime.now(dt.UTC)
    return t if t.tzinfo else t.replace(tzinfo=dt.UTC)


@app.get("/health")
async def health():
    fires = replay.list_fires()   # empty when replay_passes.parquet has no rows (#12)
    return {"ok": True, "fires": len(FIRES), "phones_connected": len(store.broker.queues),
            "dashboards_connected": len(store.events.queues), "pending_alerts": store.pending_count(),
            "model_c_exported": predictor.model_c_status()[0],
            "places": "real" if impact.real_places() is not None else "stub",
            "replay": "stub" if not fires or fires[0]["stub"] else "real",
            "firms_live": firms_live.public_status()}


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    cfg = load_config()
    try:
        lat, lon = predictor.mask_points(req.burning, req.polygon, cfg)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    lon_min, lat_min, lon_max, lat_max = cfg["static_raster"]["bbox"]   # northern Algeria (#14)
    if ((lat < max(lat_min, cfg["scope"]["lat_min"])) | (lat > lat_max) | (lon < lon_min) | (lon > lon_max)).any():
        raise HTTPException(422, f"outside scope: northern Algeria only (lat >= {cfg['scope']['lat_min']}, "
                                 f"inside lon {lon_min}..{lon_max}, lat ..{lat_max})")
    time = _utc(req.time)
    observed = _utc(req.observed_at) if req.observed_at else time
    age = max(0, int((time - observed).total_seconds() // 60))
    if req.wind:
        wind, wind_src = req.wind.model_dump(), "request"
    else:  # Open-Meteo at the fire centroid; config default on any failure
        wind, wind_src = await weather.get_wind(float(lat.mean()), float(lon.mean()), time, cfg)
    model, reason, grid = await asyncio.to_thread(      # model C (weather + boosters) never blocks the event loop
        predictor.run_model, req.model, lat, lon, wind["speed_kmh"], wind["from_deg"], cfg, time=observed)

    fire_id = req.fire_id or f"fire_{next(_fire_ids):03d}"
    villages = impact.villages_at_risk(lat, lon, grid, cfg)
    ai = ai_layer.lookup(fire_id, time, cfg)            # model C's advice on replays (#52); never creates flags
    ai_layer.annotate(villages, ai, cfg)               # ai_minutes_left + ai_opinion (#58) on each village
    FIRES[fire_id] = {"lat": lat, "lon": lon, "grid": grid, "time": time, "data_age_min": age,
                      "villages": villages}
    store.apply_rules(fire_id, villages, time, age)
    return PredictResponse(
        fire_id=fire_id, time=time, observed_at=observed, model=model, fallback_reason=reason,
        data_age_min=age, data_stale=age > cfg["data_age"]["stale_banner_min"], wind=wind,
        wind_source=wind_src, embers_applied=grid["embers_applied"],
        zones=predictor.zones_geojson(grid), cells=predictor.cells_list(grid), ai=ai_layer.public(ai),
    )


@app.get("/villages/at-risk", response_model=VillagesResponse)
async def villages_at_risk(fire_id: str | None = None):
    cfg = load_config()
    if fire_id is None and FIRES:
        fire_id = max(FIRES, key=lambda k: FIRES[k]["time"])
    f = FIRES.get(fire_id) if fire_id else None
    if f is None:
        if fire_id:
            raise HTTPException(404, f"unknown fire {fire_id}")
        return VillagesResponse(fire_id=None, time=None, data_age_min=None, data_stale=False, villages=[])
    out = []
    for v in f["villages"]:
        out.append(v | {"status": store.sticky_status(fire_id, v),
                        "last_alert_id": store.last_alert_id(fire_id, v["id"])})
    return VillagesResponse(fire_id=fire_id, time=f["time"], data_age_min=f["data_age_min"],
                            data_stale=f["data_age_min"] > cfg["data_age"]["stale_banner_min"], villages=out)


@app.get("/alerts", response_model=list[Alert])
async def list_alerts(fire_id: str | None = None, status: AlertStatus | None = None):
    out = [a for a in store.alerts.values()
           if (fire_id is None or a["fire_id"] == fire_id) and (status is None or a["status"] == status)]
    return sorted(out, key=pending_order) if status == "pending" else out   # queue: C's opinion, then B's minutes


@app.post("/alerts", response_model=Alert, dependencies=[Depends(require_operator)])
async def send_manual(body: AlertCreate):
    fires = [body.fire_id] if body.fire_id else sorted(FIRES, key=lambda k: FIRES[k]["time"], reverse=True)
    for fid in fires:
        f = FIRES.get(fid)
        v = next((x for x in f["villages"] if x["id"] == body.village_id), None) if f else None
        if v:
            return store.send(fid, v, body.level, "manual", f["time"], f["data_age_min"])
    raise HTTPException(404, "village not found within 15 km of an active fire")


def _act(fn, alert_id: str, *args):
    try:
        return fn(alert_id, *args)
    except KeyError:
        raise HTTPException(404, f"unknown alert {alert_id}") from None
    except ValueError as e:
        raise HTTPException(409, str(e)) from None


@app.post("/alerts/{alert_id}/approve", response_model=Alert, dependencies=[Depends(require_operator)])
async def approve(alert_id: str, body: AlertApprove | None = Body(default=None)):
    body = body or AlertApprove()
    if body.texts:
        bad = sorted(set(body.texts) - set(LANGS))
        if bad:
            raise HTTPException(422, f"unknown language(s) {bad}; expected {list(LANGS)}")
        if any(not t.strip() for t in body.texts.values()):
            raise HTTPException(422, "edited texts must not be empty")
    return _act(store.approve, alert_id, body.texts, body.radius_km)


@app.post("/alerts/{alert_id}/reject", response_model=Alert, dependencies=[Depends(require_operator)])
async def reject(alert_id: str, body: AlertReject):
    return _act(store.reject, alert_id, body.reason)


@app.post("/alerts/{alert_id}/cancel", response_model=Alert, dependencies=[Depends(require_operator)])
async def cancel(alert_id: str):
    return _act(store.cancel, alert_id)


@app.get("/alerts/{alert_id}/cap.xml")
async def cap_xml(alert_id: str):
    """CAP 1.2 message: Alert for a sent alert, Cancel for a cancelled one. Public once sent."""
    a = store.alerts.get(alert_id)
    if a is None:
        raise HTTPException(404, f"unknown alert {alert_id}")
    if a["status"] not in ("sent", "cancelled"):
        raise HTTPException(409, f"alert {alert_id} is {a['status']}, it was never published")
    return Response(cap.build_cap(a, load_config()), media_type="application/xml")


@app.get("/alerts/stream")
async def stream(request: Request, village_id: str | None = None):
    """Phones: sent alerts and cancels only. Pending or rejected flags never go here.

    Every (re)connection first gets the alerts already sent (and cancelled), so a phone that was off the Wi-Fi
    catches up (#2); the phone skips ids it has already shown."""
    needle = f'"village_id": {json.dumps(village_id)}' if village_id else ""   # same escaping as the message (#11)

    def keep(msg: str) -> bool:
        return needle in msg
    backlog = [sse_message("alert" if a["status"] == "sent" else "cancel", a)
               for a in store.alerts.values() if a["status"] in ("sent", "cancelled")]
    return _sse(request, store.broker, keep, backlog)


@app.get("/events")
async def events(request: Request):
    """Dashboards: flag, flag_updated, alert_sent, alert_rejected, alert_cancelled, resync (refetch /alerts)."""
    return _sse(request, store.events)


@app.get("/replay")
async def replay_list():
    return replay.list_fires()


@app.get("/replay/{fire_id}")
async def replay_passes(fire_id: str):
    r = replay.get_passes(fire_id)
    if r is None:
        raise HTTPException(404, f"unknown replay fire {fire_id}")
    return r


# --- Fire map (#29): satellite detections and fire history (api/detections.py) ---------------------------
@app.get("/detections", response_model=DetectionsResponse)
def get_detections(since: dt.datetime | None = None, until: dt.datetime | None = None):
    """Detections since..until (default: the 7 days before the newest), newest first. Stub until data exists."""
    try:
        return detections.detections(_utc(since) if since else None, _utc(until) if until else None)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/history", response_model=HistoryResponse)
def get_history():
    """Fire history grid (all years). Stub until history_grid.parquet or detections.parquet exists."""
    return detections.history()


@app.get("/scoreboard")
async def scoreboard():
    # model/artifacts/scoreboard.json, or a stub of the same shape flagged stub=true (api/scoreboard.py)
    return scoreboard_file.load()


@app.post("/reset", dependencies=[Depends(require_operator)])
async def reset():
    """Demo only: forget fires and alerts between rehearsals."""
    FIRES.clear()
    store.reset()
    return {"ok": True}


# ---- today's risk layer (#28) ------------------------------------------------------------------
from api import risk  # noqa: E402
from api.schemas import RiskResponse  # noqa: E402


@app.get("/risk", response_model=RiskResponse)
async def risk_today():
    """Today's risk cells (simplified) and very-high-risk places; creates their preventive flags once a day."""
    try:
        cfg = risk.load_config()
        loaded = risk.load(cfg)
        fw = await risk.fetch_weather(loaded[0], cfg)   # the day's fire weather caps the levels (#57)
        return risk.today(cfg, fw=fw, loaded=loaded)
    except ValueError as e:  # malformed risk file: say so instead of a bare 500
        raise HTTPException(500, str(e)) from e


@app.get("/")
async def root():
    return RedirectResponse("/dashboard/")


_DASHBOARD_DIST = ROOT / "dashboard" / "dist"
if _DASHBOARD_DIST.is_dir():
    app.mount("/dashboard", StaticFiles(directory=_DASHBOARD_DIST, html=True), name="dashboard")
else:
    log.warning("dashboard not built (%s missing): run `make dashboard-build`", _DASHBOARD_DIST)
app.mount("/alert", StaticFiles(directory=ROOT / "alert", html=True), name="alert")
