"""Return periods of the largest 2026 1-day and 3-day totals under five distributions (GEV, Gumbel,
log-normal, gamma, Weibull), for three windows:
  jul-aug  maxima from 1 July to the end of the 2026 data;
  apr-sep  rainy-season maxima (for 2026, from 1 April to the end of the data);
  annual   calendar-year maxima (for 2026, from 1 January to the end of the data).

All distributions are fitted by maximum likelihood with left-censoring at U mm: years whose maximum is
below U contribute only P(X < U). This keeps dry years and trace maxima from setting the shape of the
upper tail and removes the need for a separate probability of zero. The GEV shape parameter has the
Martins and Stedinger (2000) prior (Beta(6, 9) on c + 0.5, scipy sign convention).

The 2026 maximum is taken over the observed days, so it is a lower bound where days are missing.
Historical years need MIN_COMPLETE of the window's days. Return period T = 1 / (1 - F(x_2026)); 90 %
intervals by bootstrap resampling of years; empirical T = (n + 1) / rank.

Outputs: results/extremes_return_periods.csv, results/extremes_threshold_sensitivity.csv,
results/extremes_2026_missing_days.csv, figures/<region>_extremes_rp_<distribution>_<window>.png

Author: Ben Ingram
"""
import importlib.util
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
import matplotlib.pyplot as plt

spec = importlib.util.spec_from_file_location("analysis", Path(__file__).with_name("03_analysis.py"))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)

U = 5.0             # censoring threshold (mm)
N_BOOT = 200
T_CAP = 1000        # plot / table cap: beyond this the number means nothing with 35-65 years of data
WINDOWS = ("jul-aug", "apr-sep", "annual")
EXCLUDE = {"04502005": "HURTADO: 16 Jul-4 Aug telemetry gap, daily timing unknown"}
PRIOR = stats.beta(6, 9)

DISTS = {
    # name: (scipy dist, theta -> params, start(x) -> theta, label)
    "gev": (stats.genextreme, lambda t: (t[2], t[0], np.exp(t[1])),
            lambda x: (x.mean() - 0.45 * x.std(), np.log(0.78 * x.std()), -0.1), "GEV"),
    "gumbel": (stats.gumbel_r, lambda t: (t[0], np.exp(t[1])),
               lambda x: (x.mean() - 0.45 * x.std(), np.log(0.78 * x.std())), "Gumbel"),
    "lognormal": (stats.lognorm, lambda t: (np.exp(t[1]), 0, np.exp(t[0])),
                  lambda x: (np.log(x).mean(), np.log(np.log(x).std())), "lognormal"),
    "gamma": (stats.gamma, lambda t: (np.exp(t[0]), 0, np.exp(t[1])),
              lambda x: (np.log((x.mean() / x.std()) ** 2), np.log(x.var() / x.mean())), "gamma"),
    "weibull": (stats.weibull_min, lambda t: (np.exp(t[0]), 0, np.exp(t[1])),
                lambda x: (np.log(1.5), np.log(x.mean())), "Weibull"),
}


def fit(name, data, u=U):
    """Left-censored MLE. Returns (params, negative log-likelihood without the prior)."""
    dist, to_params, start, _ = DISTS[name]
    data = np.asarray(data, float)
    x, nc = data[data >= u], int((data < u).sum())

    def nll(t, with_prior=True):
        p = to_params(t)
        if name == "gev" and not -0.5 < p[0] < 0.5:
            return 1e12
        ll = dist.logpdf(x, *p).sum() + (nc * dist.logcdf(u, *p) if nc else 0.0)
        if with_prior and name == "gev":
            ll += PRIOR.logpdf(p[0] + 0.5)
        return -ll if np.isfinite(ll) else 1e12

    t0 = np.array(start(x))
    best = None
    for _ in range(2):  # restart once from the first optimum
        r = optimize.minimize(nll, t0, method="Nelder-Mead", options={"maxiter": 5000, "xatol": 1e-6, "fatol": 1e-8})
        t0 = r.x
        best = r
    return to_params(best.x), nll(best.x, with_prior=False)


def return_period(name, params, x):
    F = DISTS[name][0].cdf(x, *params)
    return 1 / max(1 - F, 1e-12)


def empirical_T(hist, x):
    return (len(hist) + 1) / ((hist > x).sum() + 1)


def station_job(job):
    region, code, name, k, window, hist, x26, date26, n_miss, obs_frac = job
    rng = np.random.default_rng(zlib.crc32(f"{code}-{k}-{window}".encode()))
    hist = np.asarray(hist)
    out = []
    boots = [rng.choice(hist, len(hist)) for _ in range(N_BOOT)]
    for dname in DISTS:
        params, nll = fit(dname, hist)
        T = return_period(dname, params, x26)
        bt = [return_period(dname, fit(dname, b)[0], x26) for b in boots]
        lo, hi = np.percentile(bt, [5, 95])
        n_par = len(params) - (1 if dname in ("lognormal", "gamma", "weibull") else 0)
        out.append(dict(window=window, region=region, station_code=code, station=name, duration_days=k,
                        distribution=dname, max_2026=round(x26, 1), max_2026_end_date=date26,
                        days_missing_2026=n_miss, obs_frac_2026=round(obs_frac, 3), n_years=len(hist),
                        n_censored=int((hist < U).sum()), hist_max=round(hist.max(), 1),
                        rank_wettest=int((hist > x26).sum() + 1),
                        empirical_T=round(empirical_T(hist, x26), 1),
                        T=round(T, 1), T_ci5=round(lo, 1), T_ci95=round(hi, 1),
                        aic=round(2 * n_par + 2 * nll, 2),
                        params=" ".join(f"{p:.4g}" for p in params)))
    return out


def window_bounds(region, window):
    if window == "annual":
        return "01-01", "12-31"
    if window == "apr-sep":
        return "04-01", "09-30"
    return A.windows(region)[list(A.windows(region))[5]]


MISSING = []  # station-windows whose 2026 maximum omits missing days (kept, but a lower bound)


def jobs(windows=WINDOWS):
    MISSING.clear()
    for region in ["coquimbo", "maule"]:
        series, names = A.load(region)
        for window in windows:
            a, b = window_bounds(region, window)
            for code, s in series.items():
                if code in EXCLUDE or code in A.DROP_2026:  # no usable 2026 data (see 03_analysis.DROP_2026)
                    continue
                for k in (1, 3):
                    hist = A.window_max(s[s.index.year < 2026], a, b, k).dropna()
                    # 2026: max over the data available in the window (e.g. annual: 1 Jan to end of data);
                    # a k-day sum touching a missing day is NaN, so missing days are simply ignored
                    v = s.loc["2026-" + a:"2026-" + b]
                    r = v.rolling(k).sum()
                    n_miss, obs = int(v.isna().sum()), v.notna().mean()
                    if n_miss:
                        MISSING.append(dict(window=window, region=region, station=names[code], duration_days=k,
                                            days_2026=len(v), days_missing=n_miss, obs_frac=round(obs, 3),
                                            below_90pct=obs < A.MIN_COMPLETE,
                                            missing_dates=" ".join(v.index[v.isna()].strftime("%m-%d")),
                                            max_2026_observed=round(r.max(), 1)))
                    yield (region, code, names[code], k, window, hist.values, r.max(),
                           r.idxmax().strftime("%Y-%m-%d"), n_miss, obs)


def fig(res, region, dname, window):
    d = res[(res.region == region) & (res.distribution == dname) & (res.window == window)]
    labs = sorted(d.station.unique(), key=A.short)
    h = 2.3 + 0.42 * len(labs)
    f, ax = plt.subplots(figsize=(7.4, h))
    for k, col, mk, off in [(1, A.BLUE, "o", -0.16), (3, A.ORANGE, "D", 0.16)]:
        dd = d[d.duration_days == k].set_index("station").reindex(labs)
        y = np.arange(len(labs)) + off
        lo, hi = dd.T_ci5.clip(1, T_CAP), dd.T_ci95.clip(1, T_CAP)
        ax.hlines(y, lo, hi, color=col, lw=1.2, alpha=0.7, zorder=2)
        ax.scatter(dd["T"].clip(upper=T_CAP), y, color=col, marker=mk, s=38, edgecolor=A.SURF, lw=1, zorder=4,
                   label=f"max {k}-day total (90% CI)")
        ax.scatter(dd.empirical_T, y, facecolor="none", edgecolor=A.INK2, marker=mk, s=26, lw=0.9, zorder=3,
                   label=f"empirical, {k}-day" if k == 3 else "empirical, 1-day")
    ax.set_xscale("log")
    ax.set_xlim(1, T_CAP * 1.4)
    ax.set_xticks([1, 2, 5, 10, 25, 50, 100, 250, T_CAP], ["1", "2", "5", "10", "25", "50", "100", "250", f"≥{T_CAP}"])
    ax.set_yticks(range(len(labs)), [A.short(s) for s in labs])
    ax.set_ylim(len(labs) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("return period (years) of the 2026 value")
    end = A.END[region][3:].lstrip("0")
    method = "censored MLE + Martins–Stedinger shape prior" if dname == "gev" else "censored MLE"
    note = "\nHurtado excluded (telemetry gap 16 Jul–4 Aug, daily timing unknown)." if region == "coquimbo" else ""
    span = {"annual": f"Calendar-year maxima (2026: largest storm 1 Jan–{end} Aug so far)",
            "apr-sep": f"Wet-season (Apr–Sep) maxima (2026: largest storm 1 Apr–{end} Aug so far)",
            "jul-aug": f"Annual max of Jul 1–Aug {end}"}[window]
    sub = (f"{span}; {method}; maxima < {U:g} mm censored.{note}\n"
           "Hollow markers: empirical (n+1)/rank, capped by record length when 2026 is a record.")
    top = 0.72 + 0.17 * sub.count("\n")
    wlab = {"annual": "annual return period", "apr-sep": "Apr–Sep return period",
            "jul-aug": f"Jul 1–Aug {end} return period"}[window]
    f.text(0.015, 1 - 0.22 / h, f"{region.title()}: largest 2026 storms, {DISTS[dname][3]} fit, {wlab}",
           fontsize=10, fontweight="bold", color=A.INK, va="top")
    f.text(0.015, 1 - 0.50 / h, sub, fontsize=7.4, color=A.INK2, va="top", linespacing=1.4)
    f.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=7.5)
    f.tight_layout(rect=(0, 0.42 / h, 1, 1 - top / h))
    f.savefig(A.FIG / f"{region}_extremes_rp_{dname}_{window}.png", dpi=160)
    plt.close(f)


def sensitivity():
    """GEV return period of the 2026 1-day and 3-day maxima for several censoring thresholds."""
    rows = []
    for region, code, name, k, window, hist, x26, *_ in jobs():
        r = dict(window=window, region=region, station=name, duration_days=k)
        for u in (1, 5, 10, 20):
            r[f"T_gev_u{u}"] = round(return_period("gev", fit("gev", hist, u)[0], x26), 1)
        pos = hist[hist >= 0.5]  # zero-inflated L-moment GEV, for comparison
        p0 = 1 - len(pos) / len(hist)
        F = p0 + (1 - p0) * stats.genextreme.cdf(x26, *A.gev_lmom(pos))
        r["T_zero_inflated_lmom_gev"] = round(1 / max(1 - F, 1e-12), 1)
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    with Pool() as pool:
        res = pd.DataFrame([r for out in pool.map(station_job, list(jobs())) for r in out])
    best = res.loc[res.groupby(["window", "station_code", "duration_days"]).aic.idxmin()]
    res["best_aic"] = res.index.isin(best.index)
    res.to_csv(A.RES / "extremes_return_periods.csv", index=False)
    pd.DataFrame(MISSING).to_csv(A.RES / "extremes_2026_missing_days.csv", index=False)
    print(pd.DataFrame(MISSING).to_string())
    sens = sensitivity()
    sens.to_csv(A.RES / "extremes_threshold_sensitivity.csv", index=False)
    for region in ["coquimbo", "maule"]:
        for dname in DISTS:
            for window in WINDOWS:
                fig(res, region, dname, window)
    pd.set_option("display.width", 250)
    idx = ["window", "region", "station", "duration_days"]
    piv = res.pivot_table(index=idx, columns="distribution", values="T")
    g = res.groupby(idx)
    piv["empirical"] = g.empirical_T.first()
    piv["max_2026"] = g.max_2026.first()
    piv["date"] = g.max_2026_end_date.first()
    piv["n"] = g.n_years.first()
    piv["best_aic"] = best.set_index(idx).distribution
    print(piv.round(1).to_string())
    print(sens.to_string())


if __name__ == "__main__":
    main()
