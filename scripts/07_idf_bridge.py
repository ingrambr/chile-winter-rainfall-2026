"""Compare the 2026 sub-daily maxima with the pluviograph IDF records of the SEE system
(see.utalca.cl) at the Maule stations.

data/see_annual_maxima_maule.csv holds the SEE annual maximum depths (15 min to 24 h). For each
station and duration D (30 min to 24 h), the largest 2026 depth over any D-long moving window of the
30-min telemetry is compared with the station's record, and its return period is computed with a
Gumbel distribution fitted by moments (with a 1000-resample bootstrap) and with a GEV fitted by
L-moments (Hosking 1990). Depths are multiplied by the Weiss (1964) factor 1 / (1 - 1 / (8k)),
k = number of 30-min bins in D; uncorrected depths are also written.

A telemetry record covering up to 90 min is spread evenly over its 30-min bins; longer gaps are
treated as missing. The telemetry-to-archive ratio over January-April 2026 is written as a quality flag.

Outputs: results/idf_bridge_maule.csv, figures/maule_idf_bridge.png

Author: Ben Ingram
"""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

spec = importlib.util.spec_from_file_location("analysis", Path(__file__).with_name("03_analysis.py"))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, RES = ROOT / "data", ROOT / "figures", ROOT / "results"
DURATIONS = [30, 60, 120, 240, 360, 720, 1440]  # minutes
SUSPECT = {"MELOZAL": ("2026-06-18 09:00", "2026-06-23 09:00")}
WINDOWS = {"Jan 1–Aug 22": ("2026-01-01", "2026-08-23"), "Jul 1–Aug 22": ("2026-07-01", "2026-08-23")}
N_BOOT = 1000
T_CAP = 1000
rng = np.random.default_rng(7)
EULER = 0.5772156649


def norm(s):
    import unicodedata
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().upper()


def binned(g):
    """30-min series on the station's own clock phase; long gaps are NaN."""
    g = g.sort_values("datetime")
    t0 = g["datetime"].iloc[0]
    k = ((g["datetime"] - t0).dt.total_seconds() / 1800).round().astype(int).to_numpy()
    v = np.full(k.max() + 1, np.nan)
    for ki, p, step in zip(k, g["precip_mm"].to_numpy(), g["step_minutes"].fillna(30).to_numpy()):
        n = max(1, int(round(step / 30)))
        lo = max(0, ki - n + 1)
        v[lo:ki + 1] = p / n if n <= 3 else np.nan
    idx = t0 + pd.to_timedelta(np.arange(len(v)) * 30, unit="min")
    return pd.Series(v, index=idx)


def gumbel_T(x, depth):
    a = np.sqrt(6) * np.std(x, ddof=1) / np.pi
    u = np.mean(x) - EULER * a
    F = np.exp(-np.exp(-(depth - u) / a))
    return 1 / max(1 - F, 1e-9), u, a


def gumbel_q(u, a, T):
    return u - a * np.log(-np.log(1 - 1 / T))


def gev_lmom_T(x, depth):
    """GEV fitted by L-moments (Hosking 1990); scipy's shape convention c = k."""
    x = np.sort(x)
    n = len(x)
    j = np.arange(1, n + 1)
    b0 = x.mean()
    b1 = np.sum((j - 1) / (n - 1) * x) / n
    b2 = np.sum((j - 1) * (j - 2) / ((n - 1) * (n - 2)) * x) / n
    l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    t3 = l3 / l2
    c = 2 / (3 + t3) - np.log(2) / np.log(3)
    k = 7.8590 * c + 2.9554 * c ** 2
    from scipy.special import gamma as G
    a = l2 * k / ((1 - 2 ** -k) * G(1 + k))
    xi = l1 - a * (1 - G(1 + k)) / k
    sf = stats.genextreme.sf(depth, k, loc=xi, scale=a)
    return 1 / max(sf, 1e-9)


def telemetry_ratio():
    d = pd.read_csv(DATA / "maule_2026_daily.csv", dtype={"station_code": str}, parse_dates=["date"])
    d = d[d.precip_hist_mm.notna() & (d.date < "2026-05-01")]
    g = d.groupby("station_name")[["precip_telemetry_mm", "precip_hist_mm"]].sum()
    return (g.precip_telemetry_mm / g.precip_hist_mm).round(2)


def main():
    see = pd.read_csv(DATA / "see_annual_maxima_maule.csv")
    see_names = {norm(n): i for i, n in see.drop_duplicates("station_id")[["station_id", "name"]].itertuples(index=False)}
    s = pd.read_csv(DATA / "maule_2026_30min.csv", dtype={"station_code": str}, parse_dates=["datetime"])
    ratio = telemetry_ratio()
    rows = []
    for (code, name), g in s.groupby(["station_code", "station_name"]):
        sid = next((i for n, i in see_names.items() if n.split()[0] in norm(name)), None)
        if code in A.DROP_2026 or sid is None:  # see 03_analysis.DROP_2026
            continue
        v = binned(g)
        for key, (a, b) in SUSPECT.items():
            if norm(name).startswith(key):
                v.loc[a:b] = np.nan
        am = see[see.station_id == sid]
        for wname, (a, b) in WINDOWS.items():
            w = v.loc[a:b]
            for D in DURATIONS:
                kb = D // 30
                r = w.rolling(kb, min_periods=kb).sum()
                raw = r.max()
                end = r.idxmax()
                depth = raw / (1 - 1 / (8 * kb))
                x = am[am.duration_min == D].depth_mm.to_numpy(float)
                T, u, al = gumbel_T(x, depth)
                boot = [gumbel_T(rng.choice(x, len(x)), depth)[0] for _ in range(N_BOOT)]
                rows.append(dict(
                    station_code=code, station=name, see_id=sid, window=wname, duration_min=D,
                    depth_2026_raw_mm=round(raw, 1), depth_2026_mm=round(depth, 1),
                    intensity_2026_mm_h=round(depth / (D / 60), 2),
                    end_time=end.strftime("%Y-%m-%d %H:%M"), missing_bins=int(w.isna().sum()),
                    see_years=len(x), see_period=f"{am.year.min()}-{am.year.max()}",
                    see_max_mm=round(x.max(), 1), rank_vs_see=int((x > depth).sum() + 1),
                    gumbel_T=round(min(T, T_CAP * 10), 1),
                    gumbel_T_ci5=round(min(np.percentile(boot, 5), T_CAP * 10), 1),
                    gumbel_T_ci95=round(min(np.percentile(boot, 95), T_CAP * 10), 1),
                    gev_lmom_T=round(min(gev_lmom_T(x, depth), T_CAP * 10), 1),
                    idf_10yr_mm=round(gumbel_q(u, al, 10), 1), idf_100yr_mm=round(gumbel_q(u, al, 100), 1),
                    ratio_to_100yr=round(depth / gumbel_q(u, al, 100), 2),
                    tele_over_archive_JanApr=ratio.get(name, np.nan)))
    res = pd.DataFrame(rows)
    res.to_csv(RES / "idf_bridge_maule.csv", index=False)
    a = res[res.window == "Jan 1–Aug 22"]
    print(a.pivot_table(index="station", columns="duration_min", values="gumbel_T").to_string())
    print("\nGEV-LM:")
    print(a.pivot_table(index="station", columns="duration_min", values="gev_lmom_T").to_string())
    print("\nEnd times (24 h):")
    print(a[a.duration_min == 1440][["station", "depth_2026_mm", "end_time", "see_max_mm", "rank_vs_see",
                                      "gumbel_T", "gumbel_T_ci5", "gumbel_T_ci95", "tele_over_archive_JanApr"]].to_string(index=False))
    figure(res)


def figure(res):
    bounds = [1, 2, 5, 10, 25, 50, 100, 1e9]
    labels = ["<2", "2–5", "5–10", "10–25", "25–50", "50–100", ">100"]
    cmap = ListedColormap(["#f0efec"] + A.SEQ + ["#0d3a73"])
    nrm = BoundaryNorm(bounds, cmap.N)
    order = sorted(res.station.unique(), key=A.short)
    flag = res.groupby("station").tele_over_archive_JanApr.first()
    ylab = [A.short(n) + (" *" if flag[n] < 0.9 else "") for n in order]
    f, axes = plt.subplots(1, 2, figsize=(7.4, 0.34 * len(order) + 1.9), sharey=True)
    for ax, wname in zip(axes, WINDOWS):
        piv = res[res.window == wname].pivot_table(index="station", columns="duration_min",
                                                    values="gumbel_T").reindex(order)
        ax.grid(False)
        ax.imshow(piv.to_numpy(), cmap=cmap, norm=nrm, aspect="auto")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                T = piv.iat[i, j]
                ax.text(j, i, f"{T:.0f}" if T < T_CAP else f">{T_CAP}", ha="center", va="center",
                        fontsize=6.8, color=A.SURF if T >= 25 else A.INK)
        ax.set_xticks(range(piv.shape[1]), [f"{d // 60} h" if d >= 60 else f"{d}\nmin" for d in piv.columns])
        ax.set_yticks(range(piv.shape[0]), ylab)
        ax.set_xticks(np.arange(-.5, piv.shape[1]), minor=True)
        ax.set_yticks(np.arange(-.5, piv.shape[0]), minor=True)
        ax.grid(which="minor", color=A.SURF, linewidth=2)
        ax.tick_params(which="both", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("Duration")
        ax.set_title(f"({'ab'[list(WINDOWS).index(wname)]}) {wname} 2026", loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(k)) for k in range(len(labels))]
    f.legend(handles, labels, title="Return period of the largest 2026 depth (years; Gumbel fit to SEE annual maxima)",
             ncol=len(labels), loc="lower left", bbox_to_anchor=(0.02, 0.0), frameon=False, fontsize=7,
             title_fontsize=7.5, handlelength=1.2, columnspacing=0.9)
    f.text(0.98, 0.012, "* telemetry under-records vs archive (Jan–Apr)", ha="right", fontsize=6.5, color=A.INK2)
    f.tight_layout(rect=(0, 0.09, 1, 1))
    f.savefig(FIG / "maule_idf_bridge.png", dpi=300)
    plt.close(f)


if __name__ == "__main__":
    main()
