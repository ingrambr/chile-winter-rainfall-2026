"""Aggregate the quality-controlled 2026 30-min telemetry to daily totals comparable with the
DGA archive.

Day convention: the archive value for date D is the rain from D 09:00 to D+1 09:00 in the telemetry
clock (determined with check_overlap.py over the January-April 2026 overlap).

Rain that fell during a telemetry gap (only its total is known) is redistributed over the gap's days
in proportion to the mean daily rainfall at the other stations of the region; if those stations were
dry, it stays on the day the gap ended. Days without a usable observation (coverage < 50 % and no gap
total) and manually flagged suspect days are set to missing. A missing day on which every other
observed station in the region had < DRY_MM (with at least half of them observed) is set to 0 mm.

Output: data/<region>_2026_daily.csv with columns station_code, station_name, date,
precip_telemetry_mm, coverage, gap_accum_mm, precip_hist_mm (archive value where available),
precip_best_mm (archive where available, else telemetry) and source_best.

Author: Ben Ingram
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DAY_OFFSET = pd.Timedelta(hours=9)

# Manual QC: telemetry days judged spurious and set to missing in precip_best_mm.
# MELOZAL 18-22 Jun: ~200 mm while all 13 other Maule stations had <=10 mm, with tips concentrated
# at 14-20 h each day (pattern of a sensor/maintenance artefact, not a storm).
SUSPECT = {"07357003": ("2026-06-18", "2026-06-22")}
MIN_COVERAGE = 0.5
DRY_MM = 1.0  # same threshold as a wet day in 03_analysis.py


def zero_if_all_dry(out):
    """Set missing days to 0 mm when all other (observed) stations in the region were dry that day."""
    out = out.reset_index(drop=True)
    best = out.pivot(index="date", columns="station_code", values="precip_best_mm")
    for i in out.index[out["precip_best_mm"].isna() & (out["date"] >= "2026-01-01")]:
        others = best.loc[out.at[i, "date"]].drop(out.at[i, "station_code"])
        obs = others.dropna()
        if len(obs) >= 0.5 * len(others) and (obs < DRY_MM).all():
            out.at[i, "precip_best_mm"] = 0.0
            out.at[i, "source_best"] = "missing_all_dry_zero"
    return out


def daily_for_station(g):
    g = g.sort_values("datetime")
    t = g["datetime"] - DAY_OFFSET
    day = t.dt.floor("D")
    step = g["step_minutes"].clip(upper=30)  # minutes of observed coverage contributed by each record
    out = pd.DataFrame({
        "precip_telemetry_mm": g.groupby(day)["precip_mm"].sum(),
        "coverage": (step.groupby(day).sum() / 1440).clip(upper=1).round(3),
    })
    gap = g["step_minutes"] > 180
    out["gap_accum_mm"] = g[gap].groupby(day[gap])["precip_mm"].sum()
    out = out.reindex(pd.date_range(out.index.min(), out.index.max(), freq="D"))
    out["coverage"] = out["coverage"].fillna(0.0)
    out[["precip_telemetry_mm", "gap_accum_mm"]] = out[["precip_telemetry_mm", "gap_accum_mm"]].fillna(0.0)
    # Gap records: remember where each gap started so its rain can be spread later.
    gaps = []
    for _, r in g[gap & (g["precip_mm"] > 0.5)].iterrows():
        start = (r["datetime"] - pd.Timedelta(minutes=r["step_minutes"]) - DAY_OFFSET).floor("D")
        end = (r["datetime"] - DAY_OFFSET).floor("D")
        if end > start:
            gaps.append((start, end, r["precip_mm"]))
    return out, gaps


def main():
    for region in ["coquimbo", "maule"]:
        s = pd.read_csv(DATA / f"{region}_2026_30min.csv", dtype={"station_code": str}, parse_dates=["datetime"])
        h = pd.read_csv(DATA / f"{region}_historico.csv", dtype={"CODIGO ESTACION": str})
        h["date"] = pd.to_datetime(h["FECHA"], format="%d/%m/%Y")
        h = h[h["date"] >= "2026-01-01"]

        daily, gaps, names = {}, {}, {}
        for code, g in s.groupby("station_code"):
            daily[code], gaps[code] = daily_for_station(g)
            names[code] = g["station_name"].iloc[0]
        tele = pd.DataFrame({c: d["precip_telemetry_mm"] for c, d in daily.items()})

        frames = []
        for code, d in daily.items():
            d = d.copy()
            d["precip_best_mm"] = d["precip_telemetry_mm"]
            d["gap_redistributed"] = False
            for start, end, amount in gaps[code]:
                days = pd.date_range(start, end, freq="D")
                others = tele.drop(columns=code).reindex(days).mean(axis=1)
                if others.sum() > 1.0:
                    d.loc[end, "precip_best_mm"] -= amount
                    d.loc[days, "precip_best_mm"] += amount * others / others.sum()
                    d.loc[days, "gap_redistributed"] = True
            hist = h[h["CODIGO ESTACION"] == code].set_index("date")["Precipitación_diaria"]
            d["precip_hist_mm"] = hist.reindex(d.index)
            use_hist = d["precip_hist_mm"].notna()
            d.loc[use_hist, "precip_best_mm"] = d.loc[use_hist, "precip_hist_mm"]
            d["source_best"] = np.where(use_hist, "historical_qc", "telemetry")
            miss = ((d.index >= "2026-01-01") & ~use_hist & ~d["gap_redistributed"]
                    & (d["coverage"] < MIN_COVERAGE))
            d.loc[miss, "precip_best_mm"] = np.nan
            d.loc[miss, "source_best"] = "missing"
            if code in SUSPECT:
                bad = slice(*SUSPECT[code])
                d.loc[bad, "precip_best_mm"] = np.nan
                d.loc[bad, "source_best"] = "suspect_removed"
            d.insert(0, "station_name", names[code])
            d.insert(0, "station_code", code)
            frames.append(d.rename_axis("date").reset_index())
        out = zero_if_all_dry(pd.concat(frames))
        out["precip_best_mm"] = out["precip_best_mm"].round(2)
        out.to_csv(DATA / f"{region}_2026_daily.csv", index=False)
        print(region, out.groupby("station_name").agg(last=("date", "max"), total_best=("precip_best_mm", "sum"),
              total_tele=("precip_telemetry_mm", "sum")).round(1).to_string(), sep="\n")
        f = out[(out.source_best != "telemetry") & (out.source_best != "historical_qc") & (out.date >= "2026-01-01")]
        print(f.groupby(["station_name", "source_best"]).date.agg(["count", "min", "max"]).to_string())


if __name__ == "__main__":
    main()
