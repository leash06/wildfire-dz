"""Daily fire-risk model (#27, #16): LightGBM on fire starts vs random land cells and days, per 375 m cell.

  python -m model.risk train                 # -> model/artifacts/risk_model.txt + risk_model.json
  python -m model.risk score [--date D]      # -> paths.risk_today (docs/contracts.md, read by api/risk.py)

Inputs: the clean detections (api/detections.py: archive + live FIRMS, flares dropped) and the static raster
(terrain + fuel per 375 m cell, `make static-raster`).

Samples
  fire start  a detection in a cell with none in that cell in the previous risk_model.start_quiet_days days
  negative    a random (land cell, day) over the same years with no detection in that cell that day
Features      terrain and fuel of the cell (core.static_raster), day of year (season), and the cell's fire history:
              detections and years with fire in its risk_model.history_cell_deg cell, in the YEARS BEFORE the
              sample (never the same year, so training sees what scoring today sees).
Validation    the last year is held out: ROC AUC is printed and stored, and the level thresholds are score quantiles
              (risk_model.level_quantiles) over land cells on that year's fire-season days.

The day's weather is not a feature: api/risk.py caps each cell's level by the day's Fire Weather Index (#57), so a
calm day stays calm. top_factors come from LightGBM's per-row feature contributions, grouped into plain words.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from core import static_raster
from core.config import load_config, repo_path

STATIC = list(static_raster.COLUMNS)
FEATURES = [*STATIC, "doy_sin", "doy_cos", "past_fires", "past_fire_years"]
FACTOR = {"past_fires": "past fires", "past_fire_years": "past fires", "doy_sin": "season", "doy_cos": "season",
          "fuel_tree": "forest fuel", "fuel_shrub": "forest fuel", "fuel_grass": "dry grass", "fuel_crop": "farmland",
          "fuel_built": "built-up land", "fuel_bare": "bare land", "fuel_water": "water", "slope": "steep slopes",
          "elev_std": "steep slopes", "aspect_sin": "slope facing", "aspect_cos": "slope facing", "elev": "elevation"}
MODEL_FILE, META_FILE = "risk_model.txt", "risk_model.json"
LEVELS = ("moderate", "high", "very_high")


# ---------------------------------------------------------------- samples
def land_cells(raster: static_raster.StaticRaster, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """(iy, ix) of every cell that is scored: known terrain, mostly land, north of scope.lat_min."""
    water = raster.layers["fuel_water"]
    ok = np.isfinite(raster.layers["elev"]) & (np.nan_to_num(water, nan=1.0) <= cfg["risk_model"]["land_max_water"])
    iy, ix = np.nonzero(ok)
    lat, _ = raster.cell_center(iy, ix)
    keep = lat >= cfg["scope"]["lat_min"]
    return iy[keep], ix[keep]


def detection_cells(det: pd.DataFrame, raster: static_raster.StaticRaster) -> pd.DataFrame:
    """Unique (iy, ix, day) with a detection, inside the raster. day = UTC date as datetime64[D]."""
    iy, ix, inside = raster.cell_index(det["lat"].to_numpy(), det["lon"].to_numpy())
    day = pd.to_datetime(det["t"], utc=True).dt.tz_localize(None).dt.floor("D").to_numpy()
    d = pd.DataFrame({"iy": iy[inside], "ix": ix[inside], "day": day[inside]})
    return d.drop_duplicates().sort_values(["iy", "ix", "day"]).reset_index(drop=True)


def fire_starts(cells: pd.DataFrame, quiet_days: int) -> pd.DataFrame:
    """Cell-days whose cell had no detection in the previous `quiet_days` days (a cell's first day counts)."""
    same = (cells["iy"] == cells["iy"].shift()) & (cells["ix"] == cells["ix"].shift())
    gap = (cells["day"] - cells["day"].shift()).dt.days
    return cells[~same | (gap > quiet_days)].reset_index(drop=True)


def negatives(iy: np.ndarray, ix: np.ndarray, first: pd.Timestamp, last: pd.Timestamp, n: int,
              burned: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """n random (land cell, day) pairs in [first, last], without the cell-days that had a detection."""
    k = rng.integers(0, len(iy), n)
    days = first + pd.to_timedelta(rng.integers(0, (last - first).days + 1, n), unit="D")
    d = pd.DataFrame({"iy": iy[k], "ix": ix[k], "day": days.to_numpy()})
    hit = d.merge(burned.assign(_b=1), on=["iy", "ix", "day"], how="left")["_b"].notna().to_numpy()
    return d[~hit].reset_index(drop=True)


# ---------------------------------------------------------------- features
def history(det: pd.DataFrame, cell_deg: float) -> pd.DataFrame:
    """Per (hy, hx, year): detections that year, plus the cumulative counts of the years BEFORE it."""
    t = pd.to_datetime(det["t"], utc=True)
    h = pd.DataFrame({"hy": np.floor(det["lat"].to_numpy() / cell_deg).astype(np.int64),
                      "hx": np.floor(det["lon"].to_numpy() / cell_deg).astype(np.int64),
                      "year": t.dt.year.to_numpy().astype(np.int64)})
    h = h.groupby(["hy", "hx", "year"]).size().rename("n").reset_index().sort_values(["hy", "hx", "year"])
    g = h.groupby(["hy", "hx"])
    h["upto_n"] = g["n"].cumsum()                     # through this year, so "before year Y" = the last row < Y
    h["upto_years"] = g.cumcount() + 1
    return h


def past_fires(hist: pd.DataFrame, lat: np.ndarray, lon: np.ndarray, year: np.ndarray, cell_deg: float) -> pd.DataFrame:
    """Detections and years with fire in each point's history cell, in the years before `year`."""
    q = pd.DataFrame({"hy": np.floor(lat / cell_deg).astype(np.int64), "hx": np.floor(lon / cell_deg).astype(np.int64),
                      "year": np.asarray(year, dtype=np.int64), "_i": np.arange(len(lat))})
    if hist.empty:
        return pd.DataFrame({"past_fires": np.zeros(len(q)), "past_fire_years": np.zeros(len(q))})
    m = pd.merge_asof(q.sort_values("year"), hist[["hy", "hx", "year", "upto_n", "upto_years"]].sort_values("year"),
                      on="year", by=["hy", "hx"], allow_exact_matches=False).sort_values("_i")
    return pd.DataFrame({"past_fires": np.log1p(m["upto_n"].fillna(0).to_numpy(dtype=float)),
                         "past_fire_years": m["upto_years"].fillna(0).to_numpy(dtype=float)})


def features(raster: static_raster.StaticRaster, iy, ix, days, hist: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """The model matrix (columns FEATURES) for cells (iy, ix) on `days`."""
    lat, lon = raster.cell_center(np.asarray(iy), np.asarray(ix))
    days = pd.DatetimeIndex(days)
    doy = 2 * np.pi * (days.dayofyear.to_numpy() - 1) / 365.25
    X = raster.lookup_many(lat, lon)
    X["doy_sin"], X["doy_cos"] = np.sin(doy), np.cos(doy)
    pf = past_fires(hist, lat, lon, days.year.to_numpy(), cfg["risk_model"]["history_cell_deg"])
    X["past_fires"], X["past_fire_years"] = pf["past_fires"].to_numpy(), pf["past_fire_years"].to_numpy()
    return X[FEATURES]


# ---------------------------------------------------------------- train
def samples(det: pd.DataFrame, raster: static_raster.StaticRaster, cfg: dict, seed: int) -> pd.DataFrame:
    rm = cfg["risk_model"]
    burned = detection_cells(det, raster)
    pos = fire_starts(burned, int(rm["start_quiet_days"]))
    if pos.empty:
        raise ValueError("no fire starts inside the static raster")
    iy, ix = land_cells(raster, cfg)
    first = pd.Timestamp(f"{pos['day'].min().year}-01-01")
    last = pd.Timestamp(f"{pos['day'].max().year}-12-31")
    neg = negatives(iy, ix, first, last, int(len(pos) * rm["negatives_per_start"]), burned, np.random.default_rng(seed))
    return pd.concat([pos.assign(label=1), neg.assign(label=0)], ignore_index=True)


def level_thresholds(booster: lgb.Booster, raster, hist, year: int, cfg: dict, rng: np.random.Generator,
                     n: int = 200_000) -> dict[str, float]:
    """Score quantiles over random land cells on fire-season days of `year`."""
    rm = cfg["risk_model"]
    iy, ix = land_cells(raster, cfg)
    season = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    season = season[season.month.isin(rm["season_months"])]
    k = rng.integers(0, len(iy), n)
    s = booster.predict(features(raster, iy[k], ix[k], season[rng.integers(0, len(season), n)], hist, cfg))
    return {lv: float(np.quantile(s, rm["level_quantiles"][lv])) for lv in LEVELS}


def train(cfg: dict, det: pd.DataFrame, raster: static_raster.StaticRaster) -> dict:
    """Fit on every year but the last, validate on the last; write the booster and its metadata. Returns the meta."""
    from sklearn.metrics import roc_auc_score

    rm = cfg["risk_model"]
    hist = history(det, rm["history_cell_deg"])
    s = samples(det, raster, cfg, rm["seed"])
    years = pd.DatetimeIndex(s["day"]).year
    if years.nunique() < rm["min_years"]:
        raise ValueError(f"need detections over at least {rm['min_years']} years, got {years.nunique()}")
    val_year = int(years.max())
    X = features(raster, s["iy"], s["ix"], s["day"], hist, cfg)
    tr, va = years < val_year, years == val_year
    p = rm["lgbm"]
    dtr = lgb.Dataset(X[tr], s["label"][tr])
    dva = lgb.Dataset(X[va], s["label"][va], reference=dtr)
    booster = lgb.train(dict(p["params"], seed=rm["seed"]), dtr, num_boost_round=p["num_boost_round"], valid_sets=[dva],
                        callbacks=[lgb.early_stopping(p["early_stopping_rounds"], verbose=False)])
    auc = float(roc_auc_score(s["label"][va], booster.predict(X[va])))
    meta = {"features": FEATURES, "val_year": val_year, "auc_val": round(auc, 4),
            "n_starts": int(s["label"].sum()), "n_negatives": int((s["label"] == 0).sum()),
            "years": [int(years.min()), val_year],
            "thresholds": level_thresholds(booster, raster, hist, val_year, cfg, np.random.default_rng(rm["seed"])),
            "trained_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
    art = repo_path(cfg["paths"]["artifacts"])
    art.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(art / MODEL_FILE))
    (art / META_FILE).write_text(json.dumps(meta, indent=2))
    return meta


# ---------------------------------------------------------------- score
def top_factors(contrib: np.ndarray, k: int) -> list[str]:
    """Rows of LightGBM contributions (features + bias) -> the k plain-word factors pushing risk up most."""
    words = sorted(set(FACTOR.values()))
    by_word = np.zeros((len(contrib), len(words)))
    for j, f in enumerate(FEATURES):
        by_word[:, words.index(FACTOR[f])] += contrib[:, j]
    order = np.argsort(-by_word, axis=1)[:, :k]
    return [";".join(words[w] for w in row if by_word[i, w] > 0) for i, row in enumerate(order)]


def score(cfg: dict, date: dt.date, det: pd.DataFrame, raster: static_raster.StaticRaster,
          chunk: int = 250_000) -> pd.DataFrame:
    """Every land cell's risk on `date`: the risk_today.parquet rows (docs/contracts.md)."""
    art = repo_path(cfg["paths"]["artifacts"])
    if not (art / MODEL_FILE).exists():
        raise FileNotFoundError(f"{art / MODEL_FILE} missing: run `python -m model.risk train` first")
    booster = lgb.Booster(model_file=str(art / MODEL_FILE))
    meta = json.loads((art / META_FILE).read_text())
    rm = cfg["risk_model"]
    hist = history(det, rm["history_cell_deg"])
    iy, ix = land_cells(raster, cfg)
    th = meta["thresholds"]
    parts = []
    for i in range(0, len(iy), chunk):
        a, b = iy[i:i + chunk], ix[i:i + chunk]
        X = features(raster, a, b, np.full(len(a), np.datetime64(date, "D")), hist, cfg)
        s = booster.predict(X)
        level = np.select([s >= th["very_high"], s >= th["high"], s >= th["moderate"]], list(LEVELS)[::-1], "low")
        lat, lon = raster.cell_center(a, b)
        parts.append(pd.DataFrame({"date": date.isoformat(), "lat": np.round(lat, 5), "lon": np.round(lon, 5),
                                   "score": np.round(s, 4), "level": level,
                                   "top_factors": top_factors(booster.predict(X, pred_contrib=True), rm["top_factors"])}))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- CLI
def _inputs(cfg: dict):
    from api.detections import real_detections

    det = real_detections()
    if det is None:
        sys.exit(f"no detections at {cfg['paths']['detections']} (data/README.md)")
    p = repo_path(cfg["paths"]["static_raster"])
    if not p.exists():
        sys.exit(f"no static raster at {p}: run `make static-raster`")
    return det, static_raster.load(p)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m model.risk")
    ap.add_argument("cmd", choices=["train", "score"])
    ap.add_argument("--date", help="YYYY-MM-DD (score; default today, UTC)")
    a = ap.parse_args(argv)
    cfg = load_config()
    det, raster = _inputs(cfg)
    if a.cmd == "train":
        m = train(cfg, det, raster)
        print(f"risk model: {m['n_starts']:,} fire starts, AUC {m['auc_val']} on {m['val_year']}, "
              f"thresholds {m['thresholds']}")
        return 0
    date = dt.date.fromisoformat(a.date) if a.date else dt.datetime.now(dt.UTC).date()
    df = score(cfg, date, det, raster)
    out = repo_path(cfg["paths"]["risk_today"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"{len(df):,} cells for {date} -> {out} ({df['level'].value_counts().to_dict()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
