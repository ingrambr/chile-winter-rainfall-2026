"""Synoptic diagnosis of the July-August 2026 rainfall with ERA5 (files from 06_era5_download.py).

Diagnostics
  IVT      integrated water-vapour transport (kg m-1 s-1) at the first ocean grid point 1 deg west of
           the coast, every 0.5 deg of latitude across each region's gauges (Coquimbo 29.5-32.0 S,
           Maule 34.5-36.5 S); band IVT = maximum over the band.
  AR       atmospheric-river conditions: IVT >= 250 at a coastal point. Category on the Ralph et al.
           (2019) scale from peak IVT (250/500/750/1000/1250 -> 1-5), +1 if the conditions lasted
           >= 48 h, -1 if < 24 h; event category = maximum over the band's points.
  AR day   rain day with IVT >= 250 at any point of the band at any of its four ERA5 times.
  COL      cut-off low at 500 hPa: closed minimum (Z500 at least 20 gpm higher 5 deg away in all eight
           directions), cold core, present at two consecutive times; a storm is associated with a COL
           centred off Chile (25-42 S, 90-68 W) during the storm or on the day before.
  Freezing level  ERA5 0 degC level plus surface height (m a.s.l.) on the storm's wettest day, at the
           coast and over the gauge area (needs const.nc).
Storms are runs of days with regional mean rainfall >= 5 mm and a total >= 10 mm. ERA5 times 18, 00,
06 and 12 UTC are assigned to the rain day (09:00-09:00 local) that started at the previous 13 UTC.
Regional daily rainfall is the mean of the reporting stations (>= 50 % of the network).

Outputs: results/synoptic_storms_2026.csv, results/synoptic_wettest_periods.csv,
results/synoptic_ar_days.csv, results/synoptic_cols.csv, results/synoptic_summary.txt,
figures/synoptic_chronology_2026.png, figures/synoptic_maps.png

Author: Ben Ingram
"""
import os
import importlib.util
import io
import warnings
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage, stats

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("A", ROOT / "scripts" / "03_analysis.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
import matplotlib.pyplot as plt  # noqa: E402  (backend set by 03_analysis)

# ERA5 directory (about 4 GB); override with the ERA5_DIR environment variable.
ERA = Path(os.environ.get("ERA5_DIR", Path.home() / "Data" / "ERA5" / "CentralChile_1960-2026"))
CACHE = ERA / "derived"
CACHE.mkdir(exist_ok=True)
RES, FIG = A.RES, A.FIG
G = 9.80665

BANDS = {"coquimbo": (-32.0, -29.5), "maule": (-36.5, -34.5)}
GAUGE_BOX = {"coquimbo": ((-31.7, -29.8), (-71.4, -70.3)), "maule": ((-36.5, -34.9), (-72.0, -70.7))}
REGION_LABEL = {"coquimbo": "Coquimbo", "maule": "Maule"}
COL_BOX = ((-42.0, -25.0), (-90.0, -68.0))  # lat, lon of cut-off lows counted as part of a storm
AR_MIN = 250.0
WIN = ("07-01", "08-21")
CACHE_VERSION = 3

# Approximate coastline (used only if const.nc is missing).
COAST_FALLBACK = [(-26, -70.7), (-28, -71.2), (-30, -71.4), (-32, -71.5), (-33, -71.7), (-34, -72.0),
                  (-35, -72.2), (-36, -72.8), (-37, -73.2), (-38, -73.5), (-40, -73.7), (-42, -74.2)]
COAST_LATS = np.arange(-42.0, -25.5, 0.5)


# ------------------------------------------------------------------ ERA5 input
def open_nc(path):
    """ERA5 NetCDF from the new CDS; single-level requests may arrive as a zip of two streams."""
    if zipfile.is_zipfile(path):
        z = zipfile.ZipFile(path)
        parts = [xr.open_dataset(io.BytesIO(z.read(n)), engine="h5netcdf") for n in z.namelist()
                 if "instant" in n]
        ds = xr.merge(parts, compat="override")
    else:
        ds = xr.open_dataset(path, engine="h5netcdf")
    ds = ds.drop_vars([v for v in ("expver", "number") if v in ds.coords or v in ds])
    return ds.rename({"valid_time": "time"}) if "valid_time" in ds.dims else ds


def years_available():
    ys = sorted(int(p.stem.split("_")[1]) for p in ERA.glob("sfc_*.nc"))
    return [y for y in ys if (ERA / f"pl_{y}.nc").exists()]


def load_const():
    p = ERA / "const.nc"
    if not p.exists():
        return None
    ds = open_nc(p)
    return (ds.isel(time=0, drop=True) if "time" in ds.dims else ds).load()


def coast_points(const):
    """Longitude of the first ocean point 1 deg west of the coast, per latitude."""
    out = {}
    for la in COAST_LATS:
        if const is not None:
            row = const["lsm"].sel(latitude=la, method="nearest")
            land = row.longitude.values[(row.values >= 0.5) & (row.longitude.values > -76)]
            coast = land.min() if land.size else np.interp(la, *zip(*COAST_FALLBACK))
        else:
            coast = np.interp(la, *zip(*COAST_FALLBACK))
        out[la] = float(np.round((coast - 1.0) * 2) / 2)
    return out


def rain_day(times):
    return (pd.DatetimeIndex(times) - pd.Timedelta(hours=13)).floor("D")


def detect_cols(z500, t500, lat, lon):
    """Cut-off lows on one time slice. Returns list of (lat, lon, depth_gpm)."""
    zmin = ndimage.minimum_filter(z500, size=13, mode="nearest")
    cand = np.argwhere((z500 == zmin))
    res = 0.5
    r = int(5 / res)
    dirs = [(r, 0), (-r, 0), (0, r), (0, -r), (r, r), (r, -r), (-r, r), (-r, -r)]
    out = []
    for i, j in cand:
        la, lo = lat[i], lon[j]
        if not (-42 <= la <= -20 and -95 <= lo <= -65):
            continue
        if not (r <= i < len(lat) - r and r <= j < len(lon) - r):
            continue
        ring_z = np.array([z500[i + di, j + dj] for di, dj in dirs])
        ring_t = np.array([t500[i + di, j + dj] for di, dj in dirs])
        if (ring_z - z500[i, j]).min() >= 20 and t500[i, j] < ring_t.mean():
            out.append((float(la), float(lo), float((ring_z - z500[i, j]).min())))
    return out


def derive_year(year, coast, orog):
    """Point series and COL detections for one year (cached)."""
    cf = CACHE / f"{year}.pkl"
    stamp = ((ERA / f"sfc_{year}.nc").stat().st_mtime, (ERA / f"pl_{year}.nc").stat().st_mtime,
             CACHE_VERSION, orog is not None)
    if cf.exists():
        d = pickle.load(open(cf, "rb"))
        if d.get("stamp") == stamp:
            return d
    sfc = open_nc(ERA / f"sfc_{year}.nc")
    pl = open_nc(ERA / f"pl_{year}.nc")
    lat, lon = sfc.latitude.values, sfc.longitude.values
    times = pd.DatetimeIndex(sfc.time.values)
    ivt = np.hypot(sfc["viwve"].values, sfc["viwvn"].values)
    deg0 = sfc["deg0l"].values.copy()
    if orog is not None:
        deg0 = deg0 + orog[None, :, :]
    ii = {la: int(np.abs(lat - la).argmin()) for la in coast}
    jj = {la: int(np.abs(lon - lo).argmin()) for la, lo in coast.items()}
    pts_ivt = pd.DataFrame({la: ivt[:, ii[la], jj[la]] for la in coast}, index=times)
    pts_u = pd.DataFrame({la: sfc["viwve"].values[:, ii[la], jj[la]] for la in coast}, index=times)
    pts_v = pd.DataFrame({la: sfc["viwvn"].values[:, ii[la], jj[la]] for la in coast}, index=times)
    pts_frz = pd.DataFrame({la: deg0[:, ii[la], jj[la]] for la in coast}, index=times)
    inland = {}
    for reg, ((la0, la1), (lo0, lo1)) in GAUGE_BOX.items():
        mi = (lat >= la0) & (lat <= la1)
        mj = (lon >= lo0) & (lon <= lo1)
        inland[reg] = pd.Series(deg0[:, mi][:, :, mj].mean(axis=(1, 2)), index=times)
    z500 = pl["z"].sel(pressure_level=500).values / G
    t500 = pl["t"].sel(pressure_level=500).values
    cols = []
    for k, t in enumerate(pd.DatetimeIndex(pl.time.values)):
        for la, lo, dep in detect_cols(z500[k], t500[k], lat, lon):
            cols.append((t, la, lo, dep))
    cols = pd.DataFrame(cols, columns=["time", "lat", "lon", "depth_gpm"])
    if len(cols):  # persistence: a detection within 5 deg at t-6h or t+6h
        keep = []
        for _, c in cols.iterrows():
            nb = cols[(cols.time - c.time).abs() == pd.Timedelta(hours=6)]
            keep.append(bool(((nb.lat - c.lat) ** 2 + (nb.lon - c.lon) ** 2 <= 25).any()))
        cols = cols[keep].reset_index(drop=True)
    d = {"stamp": stamp, "ivt": pts_ivt, "u": pts_u, "v": pts_v, "frz": pts_frz, "frz_inland": inland,
         "cols": cols}
    pickle.dump(d, open(cf, "wb"))
    return d


# ------------------------------------------------------------------ AR scale
def ralph_category(series):
    """Ralph et al. (2019) category of each AR event in a 6-hourly IVT series at one point.
    Returns a Series (same index) with the category of the event each time belongs to (NaN outside)."""
    on = series >= AR_MIN
    ev = (on != on.shift()).cumsum()[on]
    cat = pd.Series(np.nan, index=series.index)
    for _, idx in ev.groupby(ev).groups.items():
        peak = series.loc[idx].max()
        base = int(min(5, (peak - AR_MIN) // 250 + 1))
        hours = 6 * len(idx)
        c = base + (1 if hours >= 48 else 0) - (1 if hours < 24 else 0)
        cat.loc[idx] = max(0, min(5, c))
    return cat


def band_frame(d, region, coast):
    la0, la1 = BANDS[region]
    lats = [la for la in coast if la0 <= la <= la1]
    ivt = d["ivt"][lats]
    cats = pd.DataFrame({la: ralph_category(ivt[la]) for la in lats})
    jmax = ivt.values.argmax(axis=1)
    rows = np.arange(len(ivt))
    u = d["u"][lats].values[rows, jmax]
    v = d["v"][lats].values[rows, jmax]
    return pd.DataFrame({
        "ivt_max": ivt.max(axis=1), "ivt_mean": ivt.mean(axis=1), "lat_of_max": np.array(lats)[jmax],
        "dir_from": (np.degrees(np.arctan2(-u, -v)) % 360), "ar_cat": cats.max(axis=1),
        "frz_coast": d["frz"][lats].mean(axis=1), "frz_inland": d["frz_inland"][region],
        "rain_day": rain_day(ivt.index)}, index=ivt.index)


def col_near(cols, region, t0, t1):
    if cols is None or not len(cols):
        return pd.DataFrame()
    (la0, la1), (lo0, lo1) = COL_BOX
    m = (cols.time >= t0) & (cols.time <= t1) & cols.lat.between(la0, la1) & cols.lon.between(lo0, lo1)
    return cols[m]


# ------------------------------------------------------------------ station rainfall
def regional_daily(region):
    series, names = A.load(region)
    df = pd.DataFrame(series)
    ok = df.notna().mean(axis=1) >= 0.5
    return df[ok].mean(axis=1), df


def storms_from_daily(s, start, end, wet=5.0, min_total=10.0):
    s = s.loc[start:end]
    on = s >= wet
    grp = (on != on.shift()).cumsum()[on]
    out = []
    for _, idx in grp.groupby(grp).groups.items():
        tot = s.loc[idx].sum()
        if tot >= min_total:
            out.append((idx.min(), idx.max(), tot, s.loc[idx].idxmax(), s.loc[idx].max()))
    return pd.DataFrame(out, columns=["start", "end", "regional_total_mm", "peak_day", "peak_day_mm"])


def describe_storm(bf, cols, region, start, end, peak_day):
    sel = bf[(bf.rain_day >= start) & (bf.rain_day <= end)]
    pk = bf[bf.rain_day == peak_day]
    if sel.empty:
        return {}
    t_max = sel.ivt_max.idxmax()
    cn = col_near(cols, region, sel.index.min() - pd.Timedelta(days=1), sel.index.max())
    ar_days = sel.groupby("rain_day").ivt_max.max().ge(AR_MIN).sum()
    return {
        "ivt_peak": round(float(sel.ivt_max.max()), 0), "ivt_peak_time_utc": t_max,
        "ivt_peak_lat": sel.loc[t_max, "lat_of_max"], "ivt_dir_from_deg": round(float(sel.loc[t_max, "dir_from"])),
        "ar_category": (int(sel.ar_cat.max()) if sel.ar_cat.notna().any() else np.nan),
        "ar_days": int(ar_days),
        "col": bool(len(cn)), "col_first_utc": (cn.time.min() if len(cn) else pd.NaT),
        "col_lat": (round(float(cn.lat.mean()), 1) if len(cn) else np.nan),
        "col_lon": (round(float(cn.lon.mean()), 1) if len(cn) else np.nan),
        "frz_coast_peakday_m": round(float(pk.frz_coast.mean()), -1) if len(pk) else np.nan,
        "frz_inland_peakday_m": round(float(pk.frz_inland.mean()), -1) if len(pk) else np.nan,
        "frz_inland_storm_min_m": round(float(sel.frz_inland.min()), -1),
    }


def storm_type(r):
    if not r:
        return "no ERA5"
    ar = not np.isnan(r["ar_category"]) if isinstance(r["ar_category"], float) else True
    if ar and r["col"]:
        return "AR + cut-off low"
    if r["col"]:
        return "cut-off low"
    if ar:
        return "AR (frontal)"
    return "frontal/trough, no AR"


# ------------------------------------------------------------------ main analysis
def main():
    years = years_available()
    const = load_const()
    orog = None
    if const is not None and "z" in const:
        orog = const["z"].values / G
    coast = coast_points(const)
    print(f"ERA5 years available: {len(years)} ({years[0]}-{years[-1]}); const.nc: {const is not None}")
    hist_years = [y for y in years if y < 2026]

    data, bands = {}, {r: {} for r in BANDS}
    for y in years:
        data[y] = derive_year(y, coast, orog)
        for r in BANDS:
            bands[r][y] = band_frame(data[y], r, coast)
    cols_all = pd.concat([data[y]["cols"] for y in years], ignore_index=True)
    cols_all.to_csv(RES / "synoptic_cols.csv", index=False)

    lines = [f"ERA5 years read: {len(years)} ({', '.join(map(str, years))})",
             f"Historical years for climatology: {len(hist_years)}",
             f"Orography/land-sea mask: {'yes' if const is not None else 'no (fallback coastline; freezing level inland is above surface)'}",
             "Coastal points: " + ", ".join(f"{la:.1f}S {-lo:.1f}W" for la, lo in coast.items()
                                            if -37 <= la <= -29), ""]

    # daily band maxima climatology (May-Sep), for percentile/exceedance statements
    daily_max = {r: pd.concat([bands[r][y].groupby("rain_day").ivt_max.max() for y in years])
                 for r in BANDS}
    oni = pd.read_csv(ROOT / "data" / "oni.ascii.txt", sep=r"\s+")
    jja = oni[oni.SEAS == "JJA"].set_index("YR").ANOM

    # ---- AR days per year
    rows = []
    for r in BANDS:
        for y in years:
            dm = daily_max[r][daily_max[r].index.year == y]
            jul = dm[(dm.index.month == 7)]
            win = dm.loc[f"{y}-{WIN[0]}":f"{y}-{WIN[1]}"]
            rows.append({"region": r, "year": y, "ar_days_jul": int((jul >= AR_MIN).sum()),
                         "ar_days_jul1_aug21": int((win >= AR_MIN).sum()),
                         "max_ivt_jul1_aug21": round(float(win.max()), 0),
                         "mean_ivt_jul1_aug21": round(float(win.mean()), 0)})
    ard = pd.DataFrame(rows)
    ard.to_csv(RES / "synoptic_ar_days.csv", index=False)
    for r in BANDS:
        a = ard[ard.region == r].set_index("year")
        h = a.loc[[y for y in hist_years]]
        for col in ("ar_days_jul", "ar_days_jul1_aug21"):
            x = a.loc[2026, col]
            lines.append(f"{REGION_LABEL[r]} {col}: 2026 = {x}; hist mean {h[col].mean():.1f}, median "
                         f"{h[col].median():.0f}, max {h[col].max()} ({', '.join(map(str, h.index[h[col] == h[col].max()]))}); "
                         f"rank {int((h[col] > x).sum() + 1)} of {len(h) + 1}; years with >= 2026: "
                         f"{', '.join(map(str, h.index[h[col] >= x])) or 'none'}")
    lines.append("")

    # ---- 2026 storm chronology
    storm_rows = []
    reg_daily = {}
    for r in BANDS:
        s, _ = regional_daily(r)
        reg_daily[r] = s
        st = storms_from_daily(s, "2026-06-15", f"2026-{A.END[r]}")
        lines.append(f"{REGION_LABEL[r]} rain days >= 5 mm (regional mean), 1 Jul-21 Aug 2026: "
                     f"{int((s.loc['2026-07-01':'2026-08-21'] >= 5).sum())}")
        win_tot = s.loc[f"2026-{WIN[0]}":f"2026-{WIN[1]}"].sum()
        for _, row in st.iterrows():
            info = describe_storm(bands[r][2026], data[2026]["cols"], r, row.start, row.end, row.peak_day)
            pk = info.get("ivt_peak", np.nan)
            hist_dm = daily_max[r][daily_max[r].index.year < 2026]
            storm_rows.append({
                "region": r, "start": row.start.date(), "end": row.end.date(),
                "regional_total_mm": round(row.regional_total_mm, 1),
                "share_of_jul1_aug21_pct": (round(100 * row.regional_total_mm / win_tot, 0)
                                            if row.start >= pd.Timestamp(f"2026-{WIN[0]}") else np.nan),
                "peak_day": row.peak_day.date(), "peak_day_mm": round(row.peak_day_mm, 1), **info,
                "ivt_peak_hist_days_exceeding": int((hist_dm >= pk).sum()) if len(hist_dm) else np.nan,
                "ivt_peak_hist_pct": (round(A.emp_pct(hist_dm.values, pk), 1) if len(hist_dm) else np.nan),
                "type": storm_type(info)})
    storms = pd.DataFrame(storm_rows)
    storms.to_csv(RES / "synoptic_storms_2026.csv", index=False)
    lines.append("2026 storms (runs of regional mean rainfall >= 5 mm/day, total >= 10 mm):")
    for _, s in storms.iterrows():
        lines.append(
            f"  {REGION_LABEL[s.region]:8s} {s.start:%d %b}-{s.end:%d %b}: {s.regional_total_mm:6.1f} mm "
            f"(share {s.share_of_jul1_aug21_pct}%); IVT peak {s.ivt_peak:.0f} at {s.ivt_peak_lat}S "
            f"{s.ivt_peak_time_utc:%d %b %HZ} from {s.ivt_dir_from_deg:.0f} deg; AR cat {s.ar_category}; "
            f"AR days {s.ar_days}; COL {s.col} ({s.col_lat}, {s.col_lon}); frz coast {s.frz_coast_peakday_m:.0f} m, "
            f"inland {s.frz_inland_peakday_m:.0f} m (min {s.frz_inland_storm_min_m:.0f}); "
            f"hist days >= peak: {s.ivt_peak_hist_days_exceeding} (pct {s.ivt_peak_hist_pct}); {s.type}")
    lines.append("")

    # ---- wettest windows
    spi = pd.read_csv(RES / "regional_spi.csv").set_index("year")
    t5 = []
    for r in BANDS:
        col = [c for c in spi.columns if c.startswith(r) and "Jul 1" in c][0]
        top = spi[col].dropna().sort_values(ascending=False).head(10)
        s = reg_daily[r]
        for y, v in top.items():
            w = s.loc[f"{y}-{WIN[0]}":f"{y}-{WIN[1]}"]
            r3 = w.rolling(3).sum()
            end = r3.idxmax()
            start = end - pd.Timedelta(days=2)
            peak = w.loc[start:end].idxmax()
            row = {"region": r, "year": y, "regional_spi": round(v, 2), "oni_jja": jja.get(y, np.nan),
                   "max3d_start": start.date(), "max3d_end": end.date(), "max3d_peak_day": peak.date(),
                   "max3d_mm": round(r3.max(), 1),
                   "max3d_share_pct": round(100 * r3.max() / w.sum(), 0),
                   "wet_days_ge1": int((w >= 1).sum())}
            if y in bands[r]:
                info = describe_storm(bands[r][y], data[y]["cols"], r, start, end, peak)
                a = ard[(ard.region == r) & (ard.year == y)].iloc[0]
                row.update({k: info[k] for k in ("ivt_peak", "ivt_peak_lat", "ar_category", "col",
                                                  "frz_coast_peakday_m", "frz_inland_peakday_m")})
                row["ar_days_window"] = a.ar_days_jul1_aug21
                row["type"] = storm_type(info)
            else:
                row["type"] = "ERA5 not yet downloaded"
            t5.append(row)
    t5 = pd.DataFrame(t5)
    t5.to_csv(RES / "synoptic_wettest_periods.csv", index=False)
    lines.append("Wettest 1 Jul-21 Aug windows (regional SPI) and their largest 3-day storm:")
    lines += ["  " + l for l in t5.to_string(index=False).splitlines()]
    lines.append("")

    # ---- freezing level vs gauge altitude; altitude dependence of the anomaly
    pct = pd.read_csv(RES / "percentiles_by_station_window.csv", dtype={"station_code": str})
    alt = {}
    for r in BANDS:
        h = pd.read_csv(ROOT / "data" / f"{r}_historico.csv", dtype=str, usecols=["CODIGO ESTACION", "ALTITUD"])
        alt.update(h.drop_duplicates("CODIGO ESTACION").set_index("CODIGO ESTACION").ALTITUD.astype(float))
    for r in BANDS:
        p = pct[(pct.region == r) & (pct.window.str.startswith("Jul 1"))].dropna(subset=["spi_gamma"])
        p = p[~p.station_code.isin(A.DROP_2026)]
        a = p.station_code.map(alt)
        rho, pv = stats.spearmanr(a, p.spi_gamma)
        rho2, pv2 = stats.spearmanr(a, p.pct_of_1991_2020_median)
        lines.append(f"{REGION_LABEL[r]}: gauges {a.min():.0f}-{a.max():.0f} m; Spearman(altitude, 2026 SPI "
                     f"Jul1-Aug21) = {rho:+.2f} (p = {pv:.2f}, n = {len(p)}); (altitude, % of 1991-2020 median) "
                     f"= {rho2:+.2f} (p = {pv2:.2f})")
    lines.append("")

    # ---- soil moisture
    lp = ERA / "land_swvl_0701.nc"
    if lp.exists():
        ds = open_nc(lp)
        w = {"swvl1": 7, "swvl2": 21, "swvl3": 72}
        col = sum(ds[k] * v for k, v in w.items()) / sum(w.values())  # 0-100 cm mean volumetric water
        for r, ((la0, la1), (lo0, lo1)) in GAUGE_BOX.items():
            m = col.sel(latitude=slice(la1, la0), longitude=slice(lo0, lo1)).mean(["latitude", "longitude"])
            ser = pd.Series(m.values, index=pd.DatetimeIndex(m.time.values).year)
            h = ser[ser.index < 2026]
            lines.append(f"{REGION_LABEL[r]} soil water 0-100 cm on 1 July 2026: {ser[2026]:.3f} m3/m3; "
                         f"percentile {A.emp_pct(h.values, ser[2026]):.0f} of 1960-2025 (n={len(h)}); "
                         f"rank from driest {int((h < ser[2026]).sum() + 1)}; median {h.median():.3f}")
    else:
        lines.append("Soil moisture: land_swvl_0701.nc not downloaded yet.")

    (RES / "synoptic_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig_chronology(bands, data, reg_daily, storms)
    fig_maps(years, t5, storms, const)


# ------------------------------------------------------------------ figures
REG_COL = {"coquimbo": A.ORANGE, "maule": A.BLUE}


def fig_chronology(bands, data, reg_daily, storms):
    t0, t1 = pd.Timestamp("2026-06-25"), pd.Timestamp("2026-08-22")
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 7.4), sharex=True,
                           gridspec_kw={"height_ratios": [1, 1, 1.2, 1.0], "hspace": 0.18})
    for k, r in enumerate(BANDS):
        s = reg_daily[r].loc[t0:t1]
        ax[k].set_axisbelow(True)
        ax[k].bar(s.index + pd.Timedelta(hours=12), s.values, width=0.75, color=REG_COL[r], lw=0)
        ax[k].set_ylabel("mm day$^{-1}$")
        ax[k].set_title(f"({'ab'[k]}) {REGION_LABEL[r]}: regional mean daily rainfall (gauges)", loc="left")
        for _, st in storms[storms.region == r].iterrows():
            if st.type.startswith("AR"):
                ax[k].axvspan(pd.Timestamp(st.start), pd.Timestamp(st.end) + pd.Timedelta(days=1),
                              color=A.GRID, alpha=0.6, lw=0, zorder=0)
    for r in BANDS:
        b = bands[r][2026].loc[t0 + pd.Timedelta(hours=13):t1 + pd.Timedelta(hours=13)]
        ax[2].plot(b.index, b.ivt_max, color=REG_COL[r], lw=1.4, label=REGION_LABEL[r])
        ax[3].plot(b.index, b.frz_coast, color=REG_COL[r], lw=1.4, label=REGION_LABEL[r])
    for lvl, lab in [(250, "AR threshold (250)"), (500, "500"), (750, "750")]:
        ax[2].axhline(lvl, color=A.INK2, lw=0.8, ls="--" if lvl == 250 else ":", zorder=1)
        ax[2].text(t1, lvl, f" {lab}", va="center", ha="left", fontsize=7, color=A.INK2)
    ax[2].set_ylabel("kg m$^{-1}$ s$^{-1}$")
    ax[2].set_title("(c) Coastal IVT, maximum over the band (Coquimbo 29.5–32° S, Maule 34.5–36.5° S)", loc="left")
    ax[2].legend(loc="upper left", frameon=False, ncol=2)
    c = col_near(data[2026]["cols"], "maule", t0, t1)
    for tt in c.time.unique():
        ax[3].plot([tt - pd.Timedelta(hours=3), tt + pd.Timedelta(hours=3)], [350, 350], color=A.INK, lw=5,
                   solid_capstyle="butt")
    ax[3].text(t0 + pd.Timedelta(hours=6), 600, "▬ cut-off low at 500 hPa off Chile (25–42° S, 90–68° W)",
               fontsize=7, color=A.INK2, va="bottom")
    ax[3].set_ylim(0, None)
    ax[3].set_ylabel("m a.s.l.")
    ax[3].set_title("(d) Freezing level (0 °C) at the coastal points, ERA5", loc="left")
    ax[3].xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%d %b"))
    ax[3].xaxis.set_major_locator(plt.matplotlib.dates.DayLocator(bymonthday=[1, 8, 15, 22]))
    ax[3].set_xlim(t0, t1 + pd.Timedelta(days=1))
    fig.text(0.01, 0.005, "Grey bands in (a)–(b): storms with atmospheric-river conditions at the coast of that "
             "region. Rain days 09:00–09:00 local; ERA5 6-hourly.", fontsize=7, color=A.INK2)
    fig.savefig(FIG / "synoptic_chronology_2026.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def field_mean(year, days):
    """Mean IVT vector, Z500 and MSLP over the ERA5 times of the given rain days."""
    sfc = open_nc(ERA / f"sfc_{year}.nc")
    pl = open_nc(ERA / f"pl_{year}.nc")
    t = pd.DatetimeIndex(sfc.time.values)
    m = rain_day(t).isin(pd.DatetimeIndex(days))
    u = sfc["viwve"].isel(time=m).mean("time")
    v = sfc["viwvn"].isel(time=m).mean("time")
    z = pl["z"].sel(pressure_level=500).isel(time=m).mean("time") / G
    p = sfc["msl"].isel(time=m).mean("time") / 100
    return u.load(), v.load(), z.load(), p.load()


def draw_map(ax, u, v, z, const, title, norm, cmap):
    lon, lat = u.longitude.values, u.latitude.values
    ivt = np.hypot(u, v)
    im = ax.pcolormesh(lon, lat, ivt, cmap=cmap, norm=norm, shading="nearest", rasterized=True)
    cs = ax.contour(lon, lat, z, levels=np.arange(5000, 6000, 60), colors=A.INK, linewidths=0.6)
    ax.clabel(cs, fmt="%d", fontsize=5.5, inline_spacing=1)
    sk = 4
    ax.quiver(lon[::sk], lat[::sk], u.values[::sk, ::sk], v.values[::sk, ::sk], scale=9000, width=0.0035,
              color=A.INK2, alpha=0.8)
    if const is not None:
        ax.contour(const.longitude, const.latitude, const["lsm"], levels=[0.5], colors="#7a7974", linewidths=0.7)
    for r, (la0, la1) in BANDS.items():
        ax.plot([-70.0, -70.0], [la0, la1], color=REG_COL[r], lw=3, solid_capstyle="butt")
    ax.set_xlim(-100, -60)
    ax.set_ylim(-50, -15)
    ax.set_aspect(1 / np.cos(np.radians(32)))
    ax.grid(False)
    ax.set_xticks([-100, -90, -80, -70, -60])
    ax.set_xticklabels([f"{-x}° W" for x in ax.get_xticks()])
    ax.set_yticks([-50, -40, -30, -20])
    ax.set_yticklabels([f"{-y}° S" for y in ax.get_yticks()])
    ax.set_title(title, loc="left", fontsize=8)
    return im


def fig_maps(years, t5, storms, const):
    from matplotlib.colors import BoundaryNorm, ListedColormap
    cmap = ListedColormap(["#f4f3f0"] + A.SEQ + ["#0f3e78"])
    norm = BoundaryNorm([0, 100, 250, 400, 550, 700, 850, 2000], cmap.N)
    panels = []
    main = storms[(storms.region == "coquimbo")].sort_values("regional_total_mm").iloc[-1]
    panels.append((f"(a) 2026, {main.peak_day:%d %b} (peak day of the\n{main.start:%d}–{main.end:%d %b} storm, both regions)",
                    [(2026, [main.peak_day])]))
    later = storms[(storms.region == "maule") & (pd.to_datetime(storms.start) > pd.Timestamp(main.end))]
    if len(later):
        lm = later.sort_values("regional_total_mm").iloc[-1]
        panels.append((f"(b) 2026, {lm.peak_day:%d %b} (peak day of the\n{lm.start:%d}–{lm.end:%d %b} storm, Maule only)",
                       [(2026, [lm.peak_day])]))
    for k, r in enumerate(BANDS):
        sel = t5[(t5.region == r) & (t5.year < 2026) & (t5.year.isin(years))]
        comp = [(int(y), [d]) for y, d in zip(sel.year, sel.max3d_peak_day)]
        n_all = int(((t5.region == r) & (t5.year < 2026)).sum())
        miss = f", {n_all - len(comp)} without ERA5" if len(comp) < n_all else ""
        panels.append((f"({'cd'[k]}) {REGION_LABEL[r]}: composite peak day of the\n"
                       f"{len(comp)} wettest earlier winters (Table 5{miss})", comp))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 8.0), gridspec_kw={"hspace": 0.32, "wspace": 0.18})
    im = None
    for ax, (title, items) in zip(axes.flat, panels):
        acc = None
        for y, days in items:
            f = field_mean(y, days)
            acc = list(f) if acc is None else [a + b for a, b in zip(acc, f)]
        u, v, z, p = [a / len(items) for a in acc]
        im = draw_map(ax, u, v, z, const, title, norm, cmap)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.04, pad=0.06, aspect=40)
    cb.set_label("IVT (kg m$^{-1}$ s$^{-1}$); contours: 500 hPa height (gpm, 60 m); arrows: IVT vector; "
                 "coloured bars: gauge bands", fontsize=7)
    fig.savefig(FIG / "synoptic_maps.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
