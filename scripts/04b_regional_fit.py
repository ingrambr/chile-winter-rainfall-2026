"""One distribution per region and uncertainty intervals for the return periods of the 2026 maxima
(same windows, maxima and censoring as 04_extremes.py).

Distribution: for each region and window, the five distributions are fitted to every station's
historical 1-day and 3-day maxima, and the one with the lowest summed AIC is used at every station of
the region (SELECT_BY sets the grouping). The summed AIC is that of a joint model in which each station
and duration has its own parameters; it treats the stations as independent.

90 % intervals for T = 1 / (1 - F(x_2026)) under the chosen distribution:
  boot     non-parametric bootstrap of the historical years (N_BOOT resamples), percentile interval;
  pboot    parametric bootstrap from the fitted distribution, censored below 5 mm;
  profile  profile likelihood of the exceedance probability (Coles 2001, Sect. 2.6.6);
  models   range of T over the five distributions.

Regional summary: geometric mean of the station return periods (each capped at T_CAP years);
arithmetic and harmonic means are also saved.

Outputs: results/rp_regional_aic.csv, results/rp_best_fit.csv, results/rp_regional_mean.csv

Author: Ben Ingram
"""
import importlib.util
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special as sc, stats

spec = importlib.util.spec_from_file_location("extremes", Path(__file__).with_name("04_extremes.py"))
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
A = E.A

U, T_CAP = E.U, E.T_CAP
N_BOOT = 1000
LEVEL = 0.90
Q = (100 * (1 - LEVEL) / 2, 100 * (1 + LEVEL) / 2)
CHI2 = stats.chi2.ppf(LEVEL, 1)
SELECT_BY = ["region", "window"]  # one distribution per region and window (both durations, all stations).
# Alternatives: ["region", "window", "duration_days"] (one per panel) or ["region"] (one for every window).
MEAN = "geometric"                # regional mean drawn in the figures: geometric | arithmetic | harmonic
NAMES = list(E.DISTS)
LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)
LOG_B69 = sc.betaln(6, 9)         # Martins-Stedinger prior Beta(6, 9) on c + 0.5, as E.PRIOR


# ---------------------------------------------------------------- fast censored likelihood
# Same model, parametrisation, start values and optimiser as E.fit, with closed-form densities instead of
# scipy.stats calls (about 10x faster; checked against E.fit in check_against_04()).
def loglik(name, p, x, nc, u=U):
    """Log-likelihood (without prior) of the uncensored values x and nc values censored below u."""
    with np.errstate(all="ignore"):
        if name == "gumbel":
            loc, s = p
            z = (x - loc) / s
            lf, lF = -np.log(s) - z - np.exp(-z), -np.exp(-(u - loc) / s)
        elif name == "gamma":
            a, _, s = p
            lf = (a - 1) * np.log(x) - x / s - sc.gammaln(a) - a * np.log(s)
            lF = np.log(sc.gammainc(a, u / s))
        elif name == "lognormal":
            sg, _, scale = p
            mu = np.log(scale)
            z = (np.log(x) - mu) / sg
            lf, lF = -np.log(x * sg) - LOG_SQRT_2PI - 0.5 * z * z, sc.log_ndtr((np.log(u) - mu) / sg)
        elif name == "weibull":
            c, _, s = p
            z = x / s
            lf, lF = np.log(c / s) + (c - 1) * np.log(z) - z ** c, np.log(-np.expm1(-(u / s) ** c))
        else:  # gev, scipy genextreme sign convention (c > 0: bounded above)
            c, loc, s = p
            t = np.log1p(-c * (x - loc) / s)          # nan outside the support -> rejected below
            lf = -np.log(s) + (1 / c - 1) * t - np.exp(t / c)
            lF = -np.exp(np.log1p(-c * (u - loc) / s) / c)
        ll = lf.sum() + (nc * lF if nc else 0.0)
    return ll if np.isfinite(ll) else -np.inf


def objective(name, p, x, nc, u=U):
    """Negative log-likelihood minimised by the fit (GEV: plus the shape prior), 1e12 if invalid."""
    if name == "gev":
        if not -0.5 < p[0] < 0.5:
            return 1e12
        y = p[0] + 0.5
        ll = loglik(name, p, x, nc, u) + 5 * np.log(y) + 8 * np.log1p(-y) - LOG_B69
    else:
        ll = loglik(name, p, x, nc, u)
    return -ll if np.isfinite(ll) else 1e12


def split(data, u=U):
    data = np.asarray(data, float)
    return data[data >= u], int((data < u).sum())


def fit(name, data, t0=None, passes=2, u=U):
    """Returns (theta, params, objective). Cold start = E.fit (start(x), two passes); for the bootstrap
    the full-sample estimate is used as start with one pass."""
    to_params, start = E.DISTS[name][1], E.DISTS[name][2]
    x, nc = split(data, u)
    t = np.array(start(x) if t0 is None else t0, float)
    for _ in range(passes):
        r = optimize.minimize(lambda th: objective(name, to_params(th), x, nc, u), t, method="Nelder-Mead",
                              options={"maxiter": 5000, "xatol": 1e-6, "fatol": 1e-8})
        t = r.x
    return t, to_params(t), r.fun


def T_of(name, params, x26):
    return E.return_period(name, params, x26)


def aic(name, params, data):
    x, nc = split(data)
    k = len(params) - (1 if name in ("lognormal", "gamma", "weibull") else 0)
    return 2 * k - 2 * loglik(name, params, x, nc)


# ---------------------------------------------------------------- profile likelihood
def constrained(name, lp, f, x26):
    """Parameters with exceedance probability exp(lp) at x26; f = the remaining free parameter(s)."""
    p = np.exp(lp)
    if name == "gumbel":
        s = np.exp(f[0])
        return (x26 + s * np.log(-np.log1p(-p)), s)
    if name == "gamma":
        a = np.exp(f[0])
        return (a, 0, x26 / sc.gammainccinv(a, p))
    if name == "lognormal":
        sg = np.exp(f[0])
        return (sg, 0, np.exp(np.log(x26) + sg * sc.ndtri(p)))
    if name == "weibull":
        c = np.exp(f[0])
        return (c, 0, x26 * (-np.log(p)) ** (-1 / c))
    s, c = np.exp(f[0]), f[1]  # gev
    w = -np.log1p(-p)
    z = (1 - w ** c) / c if abs(c) > 1e-9 else -np.log(w)
    return (c, x26 - s * z, s)


def free_of(name, params):
    """Free parameter(s) of `constrained` at the unconstrained estimate (profile start)."""
    if name == "gev":
        return [np.log(params[2]), params[0]]
    return [np.log(params[1] if name == "gumbel" else params[0])]


def profile_ci(name, data, params, obj_hat, x26):
    """90 % profile-likelihood interval of T. Returns (T_lo, T_hi); T_hi = inf if unbounded."""
    x, nc = split(data)
    state = {"f": np.array(free_of(name, params), float)}

    def prof(lp):
        g = lambda f: objective(name, constrained(name, lp, f, x26), x, nc)
        if len(state["f"]) == 1:
            f0 = state["f"][0]
            r = optimize.minimize_scalar(lambda v: g([v]), bounds=(f0 - 4, f0 + 4), method="bounded",
                                         options={"xatol": 1e-7})
            best = (r.fun, np.array([r.x]))
        else:
            r = optimize.minimize(g, state["f"], method="Nelder-Mead",
                                  options={"maxiter": 4000, "xatol": 1e-7, "fatol": 1e-9})
            best = (r.fun, r.x)
        if best[0] < 1e11:
            state["f"] = best[1]
        return best[0]

    def dev(lp):
        return 2 * (prof(lp) - obj_hat) - CHI2

    lp_hat = np.log(np.clip(E.DISTS[name][0].sf(x26, *params), 1e-12, 1 - 1e-6))
    out = []
    # walk away from the estimate in steps of 0.5 in log p until the deviance crosses chi2, then refine
    for step, limit in ((-0.5, np.log(1e-9)), (0.5, np.log(1 - 1e-6))):
        state["f"] = np.array(free_of(name, params), float)
        a, root = lp_hat, None
        while root is None:
            b = max(a + step, limit) if step < 0 else min(a + step, limit)
            if dev(b) > 0:
                root = optimize.brentq(dev, *sorted((a, b)), xtol=1e-6)
            elif b == limit:
                root = np.nan  # never implausible enough: interval open on this side
            a = b
        out.append(root)
    lp_lo, lp_hi = out  # smallest / largest plausible exceedance probability
    T_hi = np.inf if np.isnan(lp_lo) else 1 / np.exp(lp_lo)
    T_lo = 1.0 if np.isnan(lp_hi) else 1 / np.exp(lp_hi)
    return T_lo, T_hi


# ---------------------------------------------------------------- jobs
def point_job(job):
    region, code, name, k, window, hist, x26, date26, n_miss, obs = job
    hist = np.asarray(hist)
    row = dict(window=window, region=region, station_code=code, station=name, duration_days=k,
               max_2026=round(x26, 1), max_2026_end_date=date26, days_missing_2026=n_miss,
               obs_frac_2026=round(obs, 3), n_years=len(hist), n_censored=int((hist < U).sum()),
               hist_max=round(hist.max(), 1), rank_wettest=int((hist > x26).sum() + 1),
               empirical_T=round(E.empirical_T(hist, x26), 1))
    fits = {}
    for d in NAMES:
        t, p, obj = fit(d, hist)
        fits[d] = (t, p, obj)
        row[f"T_{d}"] = T_of(d, p, x26)
        row[f"aic_{d}"] = aic(d, p, hist)
    return row, fits


def uncertainty_job(args):
    job, dname, (theta, params, obj_hat) = args
    region, code, name, k, window, hist, x26, *_ = job
    hist = np.asarray(hist)
    n = len(hist)
    dist = E.DISTS[dname][0]
    out = {}
    for method in ("boot", "pboot"):
        rng = np.random.default_rng(zlib.crc32(f"{code}-{k}-{window}-{method}".encode()))
        Ts = np.full(N_BOOT, np.nan)
        for b in range(N_BOOT):
            sample = rng.choice(hist, n) if method == "boot" else dist.rvs(*params, size=n, random_state=rng)
            if (sample >= U).sum() < 3:
                continue
            _, p, o = fit(dname, sample, t0=theta, passes=1)
            if o < 1e11:
                Ts[b] = T_of(dname, p, x26)
        ok = Ts[np.isfinite(Ts)]
        lo, med, hi = np.percentile(ok, [Q[0], 50, Q[1]])
        out.update({f"T_{method}_lo": lo, f"T_{method}_median": med, f"T_{method}_hi": hi,
                    f"{method}_failed": int(N_BOOT - len(ok)),
                    f"{method}_frac_over_cap": round(float((ok > T_CAP).mean()), 3)})
    out["T_profile_lo"], out["T_profile_hi"] = profile_ci(dname, hist, params, obj_hat, x26)
    return out


def regional_mean(T, how=MEAN):
    T = np.minimum(np.asarray(T, float), T_CAP)
    if how == "geometric":
        return float(np.exp(np.log(T).mean()))
    if how == "harmonic":
        return float(1 / np.mean(1 / T))
    return float(T.mean())


def check_against_04(jobs_list, n=12):
    """The fast fit must reproduce E.fit: compare T on a spread of station/window/duration jobs."""
    worst = 0.0
    for job in jobs_list[:: max(1, len(jobs_list) // n)]:
        hist, x26 = np.asarray(job[5]), job[6]
        for d in NAMES:
            T_ref = E.return_period(d, E.fit(d, hist)[0], x26)
            T_new = T_of(d, fit(d, hist)[1], x26)
            worst = max(worst, abs(T_new / T_ref - 1))
    print(f"fast fit vs 04_extremes.fit: max relative difference in T = {worst:.2e}")
    assert worst < 1e-3


def main():
    jobs_list = list(E.jobs())
    check_against_04(jobs_list)
    with Pool() as pool:
        pts = pool.map(point_job, jobs_list)
    res = pd.DataFrame([r for r, _ in pts])

    # regional choice of distribution: lowest summed AIC
    aic_cols = [f"aic_{d}" for d in NAMES]
    rows = []
    for scope in (["region", "window"], ["region", "window", "duration_days"], ["region"]):
        g = res.groupby(scope)
        sums = g[aic_cols].sum()
        wins = res.assign(best=res[aic_cols].idxmin(axis=1).str[4:]).groupby(scope).best.value_counts()
        for key, s in sums.iterrows():
            key = key if isinstance(key, tuple) else (key,)
            for d in NAMES:
                rows.append(dict(zip(scope, key), scope="+".join(scope), distribution=d, aic_sum=s[f"aic_{d}"],
                                 delta_aic=s[f"aic_{d}"] - s.min(),
                                 n_datasets=int(g.size().loc[key if len(key) > 1 else key[0]]),
                                 n_station_best=int(wins.get(key + (d,), 0)), selected=s.idxmin() == f"aic_{d}"))
    aic_tab = pd.DataFrame(rows)
    aic_tab = aic_tab[["scope", "region", "window", "duration_days", "distribution", "aic_sum", "delta_aic",
                       "n_datasets", "n_station_best", "selected"]].round(2)
    aic_tab.to_csv(A.RES / "rp_regional_aic.csv", index=False)
    chosen = aic_tab[(aic_tab.scope == "+".join(SELECT_BY)) & aic_tab.selected]
    chosen = chosen.set_index(SELECT_BY).distribution
    res["distribution"] = [chosen.loc[tuple(r[c] for c in SELECT_BY) if len(SELECT_BY) > 1 else r[SELECT_BY[0]]]
                           for _, r in res.iterrows()]
    print(aic_tab[aic_tab.scope == "+".join(SELECT_BY)].to_string())

    # uncertainty under the chosen distribution
    args = [(job, d, fits[d]) for job, (_, fits), d in zip(jobs_list, pts, res.distribution)]
    with Pool() as pool:
        unc = pd.DataFrame(pool.map(uncertainty_job, args))
    res = pd.concat([res, unc], axis=1)
    res["T"] = [r[f"T_{r.distribution}"] for _, r in res.iterrows()]
    Tm = res[[f"T_{d}" for d in NAMES]]
    res["T_models_lo"], res["T_models_hi"] = Tm.min(axis=1), Tm.max(axis=1)
    res["models_lo_dist"], res["models_hi_dist"] = Tm.idxmin(axis=1).str[2:], Tm.idxmax(axis=1).str[2:]
    lead = ["window", "region", "station_code", "station", "duration_days", "distribution", "max_2026",
            "max_2026_end_date", "days_missing_2026", "obs_frac_2026", "n_years", "n_censored", "hist_max",
            "rank_wettest", "empirical_T", "T", "T_boot_lo", "T_boot_median", "T_boot_hi", "T_pboot_lo",
            "T_pboot_median", "T_pboot_hi", "T_profile_lo", "T_profile_hi", "T_models_lo", "T_models_hi",
            "models_lo_dist", "models_hi_dist"]
    res = res[lead + [c for c in res.columns if c not in lead]]
    res.round(3).to_csv(A.RES / "rp_best_fit.csv", index=False)

    means = []
    for (region, window, k), d in res.groupby(["region", "window", "duration_days"]):
        means.append(dict(region=region, window=window, duration_days=k, distribution=d.distribution.iloc[0],
                          n_stations=len(d), plotted=MEAN,
                          **{f"mean_{h}": round(regional_mean(d["T"], h), 2)
                             for h in ("geometric", "arithmetic", "harmonic")},
                          median=round(float(np.minimum(d["T"], T_CAP).median()), 2)))
    means = pd.DataFrame(means)
    means.to_csv(A.RES / "rp_regional_mean.csv", index=False)
    pd.set_option("display.width", 250)
    print(means.to_string())
    print(res[["window", "region", "station", "duration_days", "distribution", "empirical_T", "T", "T_boot_lo",
               "T_boot_hi", "T_pboot_lo", "T_pboot_hi", "T_profile_lo", "T_profile_hi", "T_models_lo",
               "T_models_hi", "boot_failed", "pboot_failed"]].round(1).to_string())


if __name__ == "__main__":
    main()
