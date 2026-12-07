"""model.risk and model.planting (#16) on a small synthetic raster: fires burn forest in summer, never bare land."""
import copy
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from core import static_raster
from core.config import load_config
from model import planting, risk

LAT0, LON0, N = 36.5, 4.0, 40          # 40 x 40 cells of 375 m, Kabylie


def make_raster() -> static_raster.StaticRaster:
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:N, 0:N]
    forest = (xx < N // 2).astype(np.float32)                 # west half forest, east half bare
    layers = {"elev": (300 + 60 * yy).astype(np.float32),     # 300 m in the south up to ~2600 m in the north
              "elev_std": rng.uniform(5, 30, (N, N)).astype(np.float32),
              "slope": np.where(yy == 0, 45, 10).astype(np.float32),   # first row too steep to plant
              "aspect": rng.uniform(0, 360, (N, N)).astype(np.float32)}
    for f in static_raster.FUEL_NAMES:
        layers[f"fuel_{f}"] = np.zeros((N, N), np.float32)
    layers["fuel_tree"] = forest
    layers["fuel_bare"] = 1 - forest
    return static_raster.StaticRaster(lat0=LAT0, lon0=LON0, mlon=111_320 * np.cos(np.radians(LAT0)), cell_m=375.0,
                                      m_per_deg_lat=110_574.0, layers=layers)


def make_detections(raster) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for year in range(2019, 2024):
        for _ in range(250):                                  # fire starts: forest cells, July-August
            iy, ix = rng.integers(0, N), rng.integers(0, N // 2)
            day = pd.Timestamp(f"{year}-07-01", tz="UTC") + pd.Timedelta(days=int(rng.integers(0, 62)), hours=13)
            lat, lon = raster.cell_center(iy, ix)
            rows.append({"lat": float(lat), "lon": float(lon), "t": day})
    return pd.DataFrame(rows)


@pytest.fixture
def cfg(tmp_path):
    c = copy.deepcopy(load_config())
    c["paths"]["artifacts"] = str(tmp_path)
    c["risk_model"]["lgbm"]["params"]["min_data_in_leaf"] = 20
    return c


def test_fire_starts_need_a_quiet_spell():
    d = pd.DataFrame({"iy": [1, 1, 1, 2], "ix": [1, 1, 1, 1],
                      "day": pd.to_datetime(["2020-07-01", "2020-07-03", "2020-07-20", "2020-07-03"])})
    s = risk.fire_starts(d, quiet_days=7)
    assert list(zip(s.iy, s.day.dt.day)) == [(1, 1), (1, 20), (2, 3)]


def test_past_fires_only_counts_earlier_years():
    det = pd.DataFrame({"lat": [36.51] * 3, "lon": [4.01] * 3,
                        "t": pd.to_datetime(["2019-08-01", "2020-08-01", "2020-08-02"], utc=True)})
    h = risk.history(det, 0.05)
    pf = risk.past_fires(h, np.array([36.51] * 3), np.array([4.01] * 3), np.array([2019, 2020, 2021]), 0.05)
    assert pf["past_fire_years"].tolist() == [0, 1, 2]
    assert np.allclose(pf["past_fires"], np.log1p([0, 1, 3]))


def test_train_and_score_meet_the_risk_file_contract(cfg, tmp_path):
    from api import risk as api_risk

    raster = make_raster()
    det = make_detections(raster)
    meta = risk.train(cfg, det, raster)
    assert meta["auc_val"] > 0.8, meta                        # forest-in-summer is easy to learn
    th = meta["thresholds"]
    assert th["moderate"] <= th["high"] <= th["very_high"]

    summer = risk.score(cfg, dt.date(2024, 8, 1), det, raster)
    winter = risk.score(cfg, dt.date(2024, 1, 15), det, raster)
    assert len(summer) == N * N and summer["score"].between(0, 1).all()
    lon_mid = LON0 + (N // 2) * 375 / (111_320 * np.cos(np.radians(LAT0)))
    forest = summer["lon"] < lon_mid
    assert summer.loc[forest, "score"].mean() > 2 * summer.loc[~forest, "score"].mean()
    assert summer["score"].mean() > winter["score"].mean()   # season matters
    assert set(summer["level"]) <= {"low", "moderate", "high", "very_high"} and (summer["level"] == "very_high").any()
    top = summer.sort_values("score").iloc[-1]["top_factors"]
    assert top and set(top.split(";")) <= set(risk.FACTOR.values())

    path = tmp_path / "risk_today.parquet"                   # the API reads it as is
    summer.to_parquet(path, index=False)
    got = api_risk._read(str(path), 0.0)
    assert len(got) == len(summer) and isinstance(got["top_factors"].iloc[0], list)


def test_planting_rules(cfg):
    raster = make_raster()
    df = planting.build(cfg, make_detections(raster), raster)
    assert len(df) and set(df.columns) >= {"lat", "lon", "plantable", "species", "reason"}
    assert (df["reason"] != "").all()
    steep = df["lat"] < LAT0 + 375 / 110_574.0                # first row: slope 45 deg
    assert not df.loc[steep, "plantable"].any() and df.loc[steep, "reason"].str.startswith("slope").all()
    ok = df[df["plantable"]]
    assert (ok["species"] != "").all() and (df.loc[~df["plantable"], "species"] == "").all()
    high = ok["lat"] > LAT0 + (cfg["planting"]["cedar_min_elev_m"] - 300) / 60 * 375 / 110_574.0 + 0.01
    assert (ok.loc[high, "species"] == planting.CEDAR).all()  # the cedar belt up high
