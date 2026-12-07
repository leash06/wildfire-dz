"""Planting suggestions for burned land (#16, SPEC §6.4, phase 3): rules, not a trained model.

  python -m model.planting                   # -> paths.planting (model/artifacts/planting.parquet)

One row per 375 m cell of the static raster whose history cell (risk_model.history_cell_deg) burned at least
planting.min_past_fires times: lat, lon, plantable (bool), species (str, "" when not plantable), reason (str),
past_fires, fire_years.

Not plantable: mostly water, built-up or farmland, or slopes steeper than planting.max_slope_deg (erosion control
first). Species, first rule that matches:
  Atlas cedar (Cedrus atlantica)   at or above cedar_min_elev_m: the cedar belt of the Aures, Djurdjura, Babors
  Cork oak (Quercus suber)         humid north-east coast (east of cork_min_lon, north of cork_min_lat, below
                                   cork_max_elev_m): its thick bark survives fire and it resprouts
  Holm oak (Quercus ilex)          recurrent fires (>= recurrent_fire_years years): resprouts after fire
  Aleppo pine (Pinus halepensis)   elsewhere: drought-hardy, but flammable, so mixed with broadleaves
These rules come from general Mediterranean forestry and are NOT checked by the forest service (DGF). Every row
says why, so a forester can disagree with a reason, not a black box.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from core import static_raster
from core.config import load_config, repo_path
from model.risk import history

CEDAR, CORK, HOLM, ALEPPO = ("Atlas cedar (Cedrus atlantica)", "Cork oak (Quercus suber)",
                             "Holm oak (Quercus ilex)", "Aleppo pine (Pinus halepensis), mixed with broadleaves")


def burned_cells(raster: static_raster.StaticRaster, det: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Raster cells inside a history cell with >= min_past_fires detections: iy, ix, lat, lon, past_fires, fire_years."""
    deg = cfg["risk_model"]["history_cell_deg"]
    h = history(det, deg).groupby(["hy", "hx"]).agg(past_fires=("n", "sum"), fire_years=("year", "nunique"))
    h = h[h["past_fires"] >= cfg["planting"]["min_past_fires"]].reset_index()
    if h.empty:
        return pd.DataFrame(columns=["iy", "ix", "lat", "lon", "past_fires", "fire_years"])
    ny, nx = raster.shape
    iy, ix = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    iy, ix = iy.ravel(), ix.ravel()
    lat, lon = raster.cell_center(iy, ix)
    cells = pd.DataFrame({"iy": iy, "ix": ix, "lat": lat, "lon": lon,
                          "hy": np.floor(lat / deg).astype(np.int64), "hx": np.floor(lon / deg).astype(np.int64)})
    return cells.merge(h, on=["hy", "hx"]).drop(columns=["hy", "hx"])


def suggest(cells: pd.DataFrame, terrain: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Apply the rules. terrain: static_raster.lookup_many rows aligned with `cells`."""
    p = cfg["planting"]
    t = terrain.reset_index(drop=True)
    c = cells.reset_index(drop=True)
    no_data = t["elev"].isna()
    checks = [  # (blocked?, reason) in order; the first one that applies is the reason
        (no_data, "no terrain data for this cell"),
        (t["fuel_water"] > p["max_water"], "mostly water"),
        (t["fuel_built"] > p["max_built"], "built-up land"),
        (t["fuel_crop"] > p["max_crop"], "farmland: not for reforestation"),
        (t["slope"] > p["max_slope_deg"], f"slope over {p['max_slope_deg']} deg: erosion control (terraces, shrubs) first"),
    ]
    reason = pd.Series("", index=c.index)
    for blocked, why in reversed(checks):
        reason = reason.mask(blocked.fillna(False).to_numpy(), why)
    plantable = reason == ""
    fires = c["fire_years"].astype(int).astype(str) + " fire year(s)"
    cedar = t["elev"] >= p["cedar_min_elev_m"]
    cork = (c["lon"] >= p["cork_min_lon"]) & (c["lat"] >= p["cork_min_lat"]) & (t["elev"] < p["cork_max_elev_m"])
    holm = c["fire_years"] >= p["recurrent_fire_years"]
    species = np.select([cedar, cork, holm], [CEDAR, CORK, HOLM], ALEPPO)
    why = np.select(
        [cedar, cork, holm],
        ["elevation " + t["elev"].round().astype("Int64").astype(str) + " m: cedar belt",
         "humid north-east coast below " + str(p["cork_max_elev_m"]) + " m: cork bark survives fire",
         "recurrent fires (" + fires + "): a species that resprouts after fire"],
        "low, dry land: drought-hardy pine, mixed with broadleaves to slow the next fire")
    reason = reason.where(~plantable, pd.Series(why, index=c.index) + "; burned in " + fires)
    return pd.DataFrame({"lat": c["lat"].round(5), "lon": c["lon"].round(5), "plantable": plantable.to_numpy(),
                         "species": np.where(plantable, species, ""), "reason": reason.to_numpy(),
                         "past_fires": c["past_fires"].astype(int).to_numpy(),
                         "fire_years": c["fire_years"].astype(int).to_numpy()})


def build(cfg: dict, det: pd.DataFrame, raster: static_raster.StaticRaster) -> pd.DataFrame:
    cells = burned_cells(raster, det, cfg)
    if cells.empty:
        return suggest(cells.assign(fire_years=0), raster.lookup_many([], []), cfg)
    return suggest(cells, raster.lookup_many(cells["lat"].to_numpy(), cells["lon"].to_numpy()), cfg)


def main() -> int:
    from model.risk import _inputs

    cfg = load_config()
    det, raster = _inputs(cfg)
    df = build(cfg, det, raster)
    out = repo_path(cfg["paths"]["planting"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"{len(df):,} burned cells, {int(df['plantable'].sum()):,} plantable -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
