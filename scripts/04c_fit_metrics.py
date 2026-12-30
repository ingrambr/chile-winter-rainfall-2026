"""Goodness of fit of the five extreme-value distributions (AIC and Nash-Sutcliffe efficiency) per
station, region and window, with the same data, censoring and fits as 04_extremes.py.

AIC  2k - 2 log L of the left-censored fit (k = 3 for the GEV, 2 otherwise; GEV log L without the
     shape prior). Regional value: sum over stations and durations.
NSE  Nash and Sutcliffe (1970) on a quantile-quantile basis: sorted historical maxima against the
     fitted quantiles at the Weibull plotting positions i / (n + 1), over the years with x >= 5 mm.
     Regional values: pooled NSE = 1 - (sum of squared errors) / (sum of squared deviations from
     each dataset's mean), and the median and minimum station NSE.

Outputs: results/rp_fit_metrics_station.csv, results/rp_fit_metrics_regional.csv

Author: Ben Ingram
"""
import importlib.util
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("regional", Path(__file__).with_name("04b_regional_fit.py"))
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
E, A = R.E, R.A
U = R.U


def qq(name, params, hist):
    """Observed and fitted quantiles of the uncensored years (Weibull plotting positions)."""
    x = np.sort(np.asarray(hist, float))
    p = np.arange(1, len(x) + 1) / (len(x) + 1)
    keep = x >= U
    return x[keep], E.DISTS[name][0].ppf(p[keep], *params)


def job(j):
    region, code, station, k, window, hist, *_ = j
    rows = []
    for d in R.NAMES:
        _, params, _ = R.fit(d, hist)
        obs, sim = qq(d, params, hist)
        sse, sst = ((obs - sim) ** 2).sum(), ((obs - obs.mean()) ** 2).sum()
        rows.append(dict(region=region, window=window, station_code=code, station=station, duration_days=k,
                         distribution=d, n_years=len(hist), n_uncensored=len(obs),
                         aic=R.aic(d, params, hist), sse=sse, sst=sst, nse=1 - sse / sst))
    return rows


def main():
    with Pool() as pool:
        st = pd.DataFrame([r for rows in pool.map(job, list(E.jobs())) for r in rows])
    key = ["region", "window", "station_code", "duration_days"]
    st["best_aic"] = st.aic == st.groupby(key).aic.transform("min")
    st["best_nse"] = st.nse == st.groupby(key).nse.transform("max")
    st.round(4).to_csv(A.RES / "rp_fit_metrics_station.csv", index=False)

    g = st.groupby(["region", "window", "distribution"], sort=False)
    reg = pd.DataFrame({
        "n_datasets": g.size(),
        "aic_sum": g.aic.sum(),
        "n_best_aic": g.best_aic.sum(),
        "nse_pooled": 1 - g.sse.sum() / g.sst.sum(),
        "nse_median": g.nse.median(),
        "nse_min": g.nse.min(),
        "n_best_nse": g.best_nse.sum(),
    }).reset_index()
    reg["delta_aic"] = reg.aic_sum - reg.groupby(["region", "window"]).aic_sum.transform("min")
    reg["selected_aic"] = reg.delta_aic == 0
    reg = reg[["region", "window", "distribution", "n_datasets", "aic_sum", "delta_aic", "n_best_aic",
               "selected_aic", "nse_pooled", "nse_median", "nse_min", "n_best_nse"]]

    # must match the summed AIC of 04b_regional_fit.py
    ref = pd.read_csv(A.RES / "rp_regional_aic.csv")
    ref = ref[ref.scope == "region+window"].set_index(["region", "window", "distribution"]).aic_sum
    diff = (reg.set_index(["region", "window", "distribution"]).aic_sum - ref).abs().max()
    print(f"summed AIC vs rp_regional_aic.csv: max abs difference = {diff:.3f}")
    assert diff < 0.05

    reg.round(3).to_csv(A.RES / "rp_fit_metrics_regional.csv", index=False)
    pd.set_option("display.width", 200)
    print(reg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
