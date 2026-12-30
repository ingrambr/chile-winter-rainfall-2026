"""Position the 2026 window totals within each station's record.

For each station and calendar window (ending at the last complete 2026 day in the region):
  * empirical percentile, rank and Weibull return period of the 2026 total;
  * percentile under fitted zero-inflated distributions (gamma = SPI; also log-normal and Weibull),
    with a bootstrap interval for the gamma percentile;
  * Mann-Kendall test and Sen-Theil slope of the 1960-2025 totals, and a trend-adjusted percentile;
  * percentile relative to 1991-2020 and to the 2010-2025 megadrought years.
Also: the 2026 1-day and 3-day maxima from 1 July against the historical maxima (empirical),
wet-day counts, and the regional SPI (mean of the station SPIs) for every year.

Outputs: results/*.csv, figures/*.png

Author: Ben Ingram
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, RES = ROOT / "data", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
rng = np.random.default_rng(42)

# Last complete 2026 day (09:00-09:00 convention) common to every station in the region.
END = {"coquimbo": "08-21", "maule": "08-21"}  # Maule files end 22 Aug 23:30 -> last full 09-09 day is 21 Aug
# Stations whose 2026 values are not used (history is kept; every 2026 window is NaN for them).
DROP_2026 = {
    "04323007": "ALMENDRAL: the 2026 file is the VICUÑA (INIA) gauge, a different instrument and site",
    "06034003": "CONVENTO VIEJO: no valid data 28 Jul-3 Aug and 5 Aug 2026 (missed the 30 Jul-1 Aug storm)",
    "07350006": "BULLILEO EMBALSE: telemetry recorded 60 % of the archive in Jan-Apr 2026 (0.1 vs 84 mm on 15 Mar)",
}
# Historical baseline series for a 2026 station when the matched code has a short record.
BASELINE = {"07320004": ["07320002", "07320004"]}  # ARMERILLO DGA <- ARMERILLO (1960-), then DGA
MIN_COMPLETE = 0.9
HIST_YEARS = range(1960, 2026)

# Colour palette
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#2a78d6", "#1c5cab"]
DIV = LinearSegmentedColormap.from_list("div", ["#c43c3b", "#e98a7f", "#f0efec", "#86b6ef", "#1c5cab"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.titlesize": 9,
                     "axes.titleweight": "bold", "axes.titlecolor": INK})


def windows(region):
    e = END[region]
    em, ed = e.split("-")
    return {
        "Apr": ("04-01", "04-30"),
        "May": ("05-01", "05-31"),
        "Jun": ("06-01", "06-30"),
        "Jul": ("07-01", "07-31"),
        f"Aug 1–{int(ed)}": ("08-01", e),
        f"Jul 1–Aug {int(ed)}": ("07-01", e),
        f"Jan 1–Aug {int(ed)}": ("01-01", e),
    }


def load(region):
    h = pd.read_csv(DATA / f"{region}_historico.csv", dtype={"CODIGO ESTACION": str})
    h["date"] = pd.to_datetime(h["FECHA"], format="%d/%m/%Y")
    piv = h.pivot_table(index="date", columns="CODIGO ESTACION", values="Precipitación_diaria")
    d26 = pd.read_csv(DATA / f"{region}_2026_daily.csv", dtype={"station_code": str}, parse_dates=["date"])
    names = d26.drop_duplicates("station_code").set_index("station_code")["station_name"]
    series = {}
    for code in names.index:
        src = BASELINE.get(code, [code])
        s = piv[src[0]].copy()
        for alt in src[1:]:
            s = s.combine_first(piv[alt])
        s = s[s.index < "2026-01-01"].dropna()
        s26 = d26[d26.station_code == code].set_index("date")["precip_best_mm"]
        if code in DROP_2026:
            s26 = s26 * np.nan
        series[code] = pd.concat([s, s26.loc["2026-01-01":f"2026-{END[region]}"]])
    return series, names


def usable(v, year):
    """Historical years need MIN_COMPLETE of the window's days; 2026 uses whatever days are available
    (missing days are simply left out)."""
    return v.notna().any() if year >= 2026 else v.notna().mean() >= MIN_COMPLETE


def window_totals(s, start, end):
    """Total per year over the calendar window; NaN if the year is not usable (see usable)."""
    out = {}
    for y in sorted(set(s.index.year)):
        days = pd.date_range(f"{y}-{start}", f"{y}-{end}")
        v = s.reindex(days)
        out[y] = v.sum() if usable(v, y) else np.nan
    return pd.Series(out)


def window_max(s, start, end, k):
    out = {}
    for y in sorted(set(s.index.year)):
        days = pd.date_range(f"{y}-{start}", f"{y}-{end}")
        v = s.reindex(days)
        out[y] = v.rolling(k).sum().max() if usable(v, y) else np.nan
    return pd.Series(out)


def emp_pct(hist, x):
    hist = np.asarray(hist)
    return 100 * ((hist < x).sum() + 0.5 * (hist == x).sum()) / len(hist)


def rank(hist, x):
    """Rank of x among the historical values (1 = wettest); NaN when x is missing."""
    return np.nan if np.isnan(x) else int((np.asarray(hist) > x).sum() + 1)


def zi_cdf(hist, x, dist):
    """Zero-inflated CDF: P(0) + (1-P(0)) * F_dist(x) fitted to positive values."""
    hist = np.asarray(hist)
    pos = hist[hist > 0.1]
    p0 = 1 - len(pos) / len(hist)
    params = dist.fit(pos, floc=0)
    ll = dist.logpdf(pos, *params).sum()
    return p0 + (1 - p0) * dist.cdf(x, *params), params, p0, ll


def gev_lmom(x):
    """GEV parameters (scipy genextreme convention) by L-moments (Hosking 1997)."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    i = np.arange(1, n + 1)
    b0 = x.mean()
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x) / n
    l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    c = 2 / (3 + l3 / l2) - np.log(2) / np.log(3)
    k = 7.8590 * c + 2.9554 * c ** 2
    g = np.exp(__import__("math").lgamma(1 + k))
    alpha = l2 * k / ((1 - 2 ** -k) * g)
    xi = l1 - alpha * (1 - g) / k
    return k, xi, alpha


def mann_kendall(y):
    y = np.asarray(y.dropna())
    t = np.asarray(y)
    n = len(t)
    s = sum(np.sign(t[j] - t[i]) for i in range(n - 1) for j in range(i + 1, n))
    _, counts = np.unique(t, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - sum(c * (c - 1) * (2 * c + 5) for c in counts)) / 18
    z = (s - np.sign(s)) / np.sqrt(var) if s != 0 else 0.0
    return s / (0.5 * n * (n - 1)), 2 * (1 - stats.norm.cdf(abs(z)))


def sen_slope(y):
    y = y.dropna()
    x, v = y.index.values.astype(float), y.values
    i, j = np.triu_indices(len(x), 1)
    return np.median((v[j] - v[i]) / (x[j] - x[i]))


def analyse(region):
    series, names = load(region)
    wins = windows(region)
    rows, totals, maxes = [], {}, []
    for code, s in series.items():
        name = names[code]
        for wname, (a, b) in wins.items():
            tot = window_totals(s, a, b)
            totals[(code, wname)] = tot
            x = tot.get(2026, np.nan)
            hist = tot.loc[:2025].dropna()
            n = len(hist)
            r = dict(region=region, station_code=code, station=name, window=wname, value_2026=round(x, 1),
                     n_years=n, first_year=int(hist.index.min()), hist_median=round(hist.median(), 1),
                     hist_mean=round(hist.mean(), 1), hist_max=round(hist.max(), 1),
                     hist_max_year=int(hist.idxmax()))
            # Trend (historical years only, so also reported when 2026 is incomplete)
            tau, p = mann_kendall(hist)
            slope = sen_slope(hist)
            r["mk_tau"], r["mk_p"], r["sen_mm_per_decade"] = round(tau, 3), round(p, 3), round(10 * slope, 1)
            if np.isnan(x):  # 2026 window incomplete (< MIN_COMPLETE of days observed)
                rows.append(r)
                continue
            norm = hist.loc[1991:2020]
            r["pct_of_1991_2020_median"] = round(100 * x / norm.median(), 0) if norm.median() > 0 else np.nan
            r["rank_wettest"] = int((hist > x).sum() + 1)
            r["empirical_pct"] = round(emp_pct(hist, x), 1)
            r["return_period_yr"] = round((n + 1) / r["rank_wettest"], 1)
            # Fitted distributions (zero-inflated)
            fits = {}
            for dname, dist in [("gamma", stats.gamma), ("lognorm", stats.lognorm), ("weibull", stats.weibull_min)]:
                F, params, p0, ll = zi_cdf(hist, x, dist)
                fits[dname] = (F, ll, len(params) - 1)
                r[f"{dname}_pct"] = round(100 * F, 2)
            r["best_fit_aic"] = min(fits, key=lambda k: 2 * fits[k][2] - 2 * fits[k][1])
            Fg = fits["gamma"][0]
            r["spi_gamma"] = round(stats.norm.ppf(np.clip(Fg, 1e-4, 1 - 1e-4)), 2)
            r["gamma_return_period_yr"] = min(round(1 / max(1 - Fg, 1e-4), 0), 1000)  # capped: beyond any meaningful extrapolation
            boot = [zi_cdf(rng.choice(hist.values, n), x, stats.gamma)[0] for _ in range(300)]
            r["gamma_pct_ci5"], r["gamma_pct_ci95"] = np.round(100 * np.percentile(boot, [5, 95]), 1)
            ks = stats.kstest(hist[hist > 0.1], "gamma", args=stats.gamma.fit(hist[hist > 0.1], floc=0))
            r["gamma_ks_p"] = round(ks.pvalue, 3)
            resid = hist - slope * (hist.index - 2026)  # history expressed at 2026's trend level
            r["trend_adj_pct"] = round(emp_pct(resid.clip(lower=0), x), 1)
            r["pct_vs_1991_2020"] = round(emp_pct(norm, x), 1)
            r["pct_vs_2010_2025"] = round(emp_pct(hist.loc[2010:2025], x), 1)
            rows.append(r)

        # Daily extremes and wet days in Jul 1 - end
        a, b = wins[list(wins)[5]]
        for k in (1, 3):
            mx = window_max(s, a, b, k)
            h = mx.loc[:2025].dropna()
            x = mx.get(2026, np.nan)
            maxes.append(dict(region=region, station_code=code, station=name, duration_days=k,
                              max_2026=round(x, 1), hist_median=round(h.median(), 1), hist_max=round(h.max(), 1),
                              rank_wettest=rank(h, x), n_years=len(h),
                              empirical_pct=np.nan if np.isnan(x) else round(emp_pct(h, x), 1)))
        wd = {}
        for y in sorted(set(s.index.year)):
            v = s.reindex(pd.date_range(f"{y}-{a}", f"{y}-{b}"))
            wd[y] = (v >= 1).sum() if usable(v, y) else np.nan
        wd = pd.Series(wd)
        h = wd.loc[:2025].dropna()
        x = wd.get(2026, np.nan)
        maxes.append(dict(region=region, station_code=code, station=name, duration_days="wet days >=1mm",
                          max_2026=x, hist_median=h.median(), hist_max=h.max(),
                          rank_wettest=rank(h, x), n_years=len(h),
                          empirical_pct=np.nan if np.isnan(x) else round(emp_pct(h, x), 1)))
    return pd.DataFrame(rows), totals, pd.DataFrame(maxes), series, names


def regional_index(totals, codes, wname):
    """Mean gamma-SPI across stations, per year; requires >= 50% of stations."""
    spi = {}
    for c in codes:
        tot = totals[(c, wname)].dropna()
        hist = tot.loc[[y for y in tot.index if y < 2026]]
        pos = hist[hist > 0.1]
        p0 = 1 - len(pos) / len(hist)
        prm = stats.gamma.fit(pos, floc=0)
        F = p0 + (1 - p0) * stats.gamma.cdf(tot, *prm)
        spi[c] = pd.Series(stats.norm.ppf(np.clip(F, 1e-4, 1 - 1e-4)), index=tot.index)
    df = pd.DataFrame(spi)
    ok = df.notna().mean(axis=1) >= 0.5
    return df[ok].mean(axis=1)


# ---------------------------------------------------------------- figures
def short(n):
    return (n.replace("(ESCUELA AGRICOLA)", "(E.A.)").replace("SAN MANUEL EN PERQUILAUQUEN", "SAN MANUEL")
            .replace("EMBALSE", "EMB.").title())


def grid(n):
    ncol = 5 if n > 12 else (5 if n == 10 else 4)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.15 * nrow), squeeze=False)
    for ax in axes.flat[n:]:
        ax.remove()
    return fig, axes.flat


def fig_cumulative(region, series, names):
    end = pd.Timestamp(f"2026-{END[region]}")
    codes = list(series)
    fig, axes = grid(len(codes))
    for ax, c in zip(axes, codes):
        s = series[c]
        curves = {}
        for y in sorted(set(s.index.year)):
            days = pd.date_range(f"{y}-01-01", f"{y}-12-31")
            v = s.reindex(days)
            if y < 2026 and v.notna().mean() < MIN_COMPLETE:
                continue
            doy = np.arange(len(v)) + 1
            curves[y] = pd.Series(v.fillna(0).cumsum().values[:365], index=doy[:365])
        hist = pd.DataFrame({y: v for y, v in curves.items() if y < 2026})
        q = hist.quantile([0, .1, .25, .5, .75, .9, 1], axis=1).T
        x = q.index
        ax.fill_between(x, q[0], q[1], color=SEQ[0], lw=0, label="min–max")
        ax.fill_between(x, q[.1], q[.9], color=SEQ[1], lw=0, label="10–90th pct")
        ax.fill_between(x, q[.25], q[.75], color=SEQ[2], lw=0, label="25–75th pct")
        ax.plot(x, q[.5], color=SEQ[4], lw=1.2, label="median")
        c26 = curves[2026]
        nd = (end - pd.Timestamp("2026-01-01")).days + 1
        ax.plot(c26.index[:nd], c26.values[:nd], color=ORANGE, lw=2, label="2026")
        ax.set_title(f"{short(names[c])}  (n={hist.shape[1]})", loc="left")
        ax.set_xticks([1, 91, 182, 274], ["Jan", "Apr", "Jul", "Oct"])
        ax.set_xlim(1, 365)
        ax.set_ylim(0, None)
    axes[0].set_ylabel("cumulative rainfall since 1 Jan (mm)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"{region.title()}: 2026 cumulative rainfall vs historical distribution (to {end:%d %b})",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(FIG / f"{region}_cumulative_fan.png", dpi=160)
    plt.close(fig)


def fig_pdf(region, totals, names, wname):
    """Density histogram of historical totals with fitted PDFs (continuous part of the zero-inflated
    fits, scaled by 1 - P(dry) so the area matches the histogram of wet years) and 2026."""
    codes = list(names.index)
    fits = [("gamma", stats.gamma, SEQ[4], "-"), ("lognormal", stats.lognorm, "#1baf7a", "--"),
            ("Weibull", stats.weibull_min, "#6250d6", ":")]
    fig, axes = grid(len(codes))
    for ax, c in zip(axes, codes):
        tot = totals[(c, wname)]
        hist = tot.loc[:2025].dropna()
        x26 = tot[2026]
        pos = hist[hist > 0.1]
        p0 = 1 - len(pos) / len(hist)
        xmax = np.nanmax([hist.max(), x26]) * 1.08
        ax.hist(pos, bins=np.linspace(0, hist.max() * 1.0001, 16), density=True, weights=np.full(len(pos), 1 - p0),
                color=SEQ[1], edgecolor=SURF, lw=1, label="historical years (density)")
        xx = np.linspace(xmax / 600, xmax, 600)
        for lab, dist, col, ls in fits:
            prm = dist.fit(pos, floc=0)
            ax.plot(xx, (1 - p0) * dist.pdf(xx, *prm), color=col, lw=1.4, ls=ls, label=f"{lab} fit")
        ymax = ax.get_ylim()[1]
        ax.set_ylim(0, ymax)
        if np.isnan(x26):
            ax.text(0.97, 0.6, "2026 incomplete", transform=ax.transAxes, ha="right", color=INK2, fontsize=7.5)
        else:
            ax.axvline(x26, color=ORANGE, lw=1.6, label="2026")
            ax.text(x26, ymax * 0.6, f" 2026\n {x26:.0f} mm ", color=INK, fontsize=7.5,
                    ha="right" if x26 > xmax * 0.6 else "left")
        ax.set_xlim(0, xmax)
        ax.set_yticklabels([])
        ax.set_title(short(names[c]), loc="left")
        if p0 > 0:
            ax.set_title(f"dry years {100 * p0:.0f}%", loc="right", fontsize=7, fontweight="normal", color=INK2)
    axes[0].set_ylabel("probability density")
    h, l = max((ax.get_legend_handles_labels() for ax in axes), key=lambda hl: len(hl[1]))
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False)
    fig.suptitle(f"{region.title()}: {wname} totals (mm): histogram, fitted PDFs and 2026",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(FIG / f"{region}_pdf_{slug(wname)}.png", dpi=160)
    plt.close(fig)


def fig_distribution(region, totals, names, wname):
    codes = list(names.index)
    fig, axes = grid(len(codes))
    for ax, c in zip(axes, codes):
        tot = totals[(c, wname)]
        hist = tot.loc[:2025].dropna().sort_values()
        x26 = tot[2026]
        n = len(hist)
        pp = (np.arange(1, n + 1)) / (n + 1)
        ax.scatter(hist.values, 100 * pp, s=9, color=BLUE, edgecolor=SURF, lw=0.5, zorder=3, label="historical years")
        pos = hist[hist > 0.1]
        p0 = 1 - len(pos) / n
        prm = stats.gamma.fit(pos, floc=0)
        xx = np.linspace(0, np.nanmax([hist.max(), x26]) * 1.08, 300)
        ax.plot(xx, 100 * (p0 + (1 - p0) * stats.gamma.cdf(xx, *prm)), color=SEQ[4], lw=1.2, label="gamma fit")
        if np.isnan(x26):
            ax.text(0.97, 0.06, "2026 incomplete", transform=ax.transAxes, ha="right", color=INK2, fontsize=7.5)
        else:
            F = p0 + (1 - p0) * stats.gamma.cdf(x26, *prm)
            ax.axvline(x26, color=ORANGE, lw=1.6, label="2026")
            ax.text(x26, 6, f" 2026\n {100*F:.1f}th", color=INK, fontsize=7.5,
                    ha="right" if x26 > xx.max() * 0.6 else "left")
        ax.set_title(short(names[c]), loc="left")
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("non-exceedance (%)")
    h, l = max((ax.get_legend_handles_labels() for ax in axes), key=lambda hl: len(hl[1]))
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"{region.title()}: {wname} totals (mm): empirical distribution, gamma fit and 2026",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(FIG / f"{region}_distribution_{slug(wname)}.png", dpi=160)
    plt.close(fig)


def fig_timeseries(region, totals, names, wname, res):
    codes = list(names.index)
    fig, axes = grid(len(codes))
    for ax, c in zip(axes, codes):
        tot = totals[(c, wname)].dropna()
        hist = tot[tot.index < 2026]
        ax.bar(hist.index, hist.values, width=0.8, color=BLUE, lw=0)
        if 2026 in tot.index:
            ax.bar([2026], [tot[2026]], width=0.8, color=ORANGE, lw=0)
        sl = sen_slope(hist)
        yrs = np.array([hist.index.min(), 2025])
        ax.plot(yrs, hist.median() + sl * (yrs - np.median(hist.index)), color=INK, lw=1, ls="--")
        rr = res[(res.station_code == c) & (res.window == wname)].iloc[0]
        ax.set_title(short(names[c]), loc="left")
        r26 = "2026 incomplete" if np.isnan(rr.value_2026) else f"2026 rank {int(rr.rank_wettest)}/{rr.n_years + 1}"
        ax.text(0.01, 0.97, f"Sen {rr.sen_mm_per_decade:+.0f} mm/dec, MK p={rr.mk_p:.2f}\n{r26}",
                transform=ax.transAxes, va="top", fontsize=7, color=INK2, zorder=5,
                bbox=dict(boxstyle="round,pad=0.2", fc=SURF, ec="none", alpha=0.85))
    axes[0].set_ylabel("mm")
    fig.suptitle(f"{region.title()}: {wname} totals by year (2026 in orange, dashed = Sen-slope trend)",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / f"{region}_timeseries_{slug(wname)}.png", dpi=160)
    plt.close(fig)


def fig_heatmap(res):
    res = res.copy()
    res["label"] = res.apply(lambda r: "incomplete" if np.isnan(r.value_2026)
                             else f"{r.empirical_pct:.0f}\n#{int(r.rank_wettest)}/{r.n_years + 1}", axis=1)
    blocks = [(rg, d) for rg, d in res.groupby("region", sort=False)]
    fig, axes = plt.subplots(2, 1, figsize=(10, 9.6), gridspec_kw={"hspace": 0.18, "height_ratios": [10, 14]})
    for ax, (rg, d) in zip(axes, blocks):
        wins = list(dict.fromkeys(d.window))
        st = list(dict.fromkeys(d.station))
        m = d.pivot(index="station", columns="window", values="empirical_pct").loc[st, wins]
        lab = d.pivot(index="station", columns="window", values="label").loc[st, wins]
        ax.imshow(m.values, cmap=DIV, vmin=0, vmax=100, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.values[i, j]
                ax.text(j, i, lab.values[i, j], ha="center", va="center", fontsize=6.8,
                        color="white" if (v > 85 or v < 12) else INK)
        ax.set_xticks(range(len(wins)), wins, rotation=0, fontsize=7.5)
        ax.set_yticks(range(len(st)), [short(s) for s in st])
        ax.tick_params(length=0)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xticks(np.arange(-.5, len(wins)), minor=True)
        ax.set_yticks(np.arange(-.5, len(st)), minor=True)
        ax.grid(which="minor", color=SURF, lw=2)
        ax.set_title(rg.title(), loc="left")
    sm = plt.cm.ScalarMappable(cmap=DIV, norm=plt.Normalize(0, 100))
    cb = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.04, pad=0.08, aspect=50)
    cb.set_label("empirical percentile of 2026 total (0 = driest on record, 100 = wettest)")
    cb.outline.set_visible(False)
    fig.suptitle("2026 rainfall percentile by station and window  (cell: percentile, rank wettest / years)",
                 x=0.01, y=0.93, ha="left", fontweight="bold", color=INK)
    fig.savefig(FIG / "percentile_heatmap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_regional(reg_idx):
    fig, axes = plt.subplots(len(reg_idx), 1, figsize=(10, 2.6 * len(reg_idx)), sharex=True)
    for ax, (key, s) in zip(np.atleast_1d(axes), reg_idx.items()):
        cols = [ORANGE if y == 2026 else (BLUE if v >= 0 else "#e98a7f") for y, v in s.items()]
        ax.bar(s.index, s.values, color=cols, width=0.8, lw=0)
        ax.axhline(0, color=INK2, lw=0.8)
        rank = int((s.drop(2026) > s[2026]).sum() + 1)
        rg, wname = key.split(" | ")
        ax.set_title(f"{rg.title()}, regional mean SPI, {wname}:  2026 = {s[2026]:+.2f}  (rank {rank} of {len(s)})", loc="left")
        ax.set_ylabel("SPI (gamma)")
    fig.tight_layout()
    fig.savefig(FIG / "regional_spi.png", dpi=160)
    plt.close(fig)


def slug(s):
    return s.replace(" ", "").replace("–", "-").lower()


def main():
    allres, allmax, reg_idx = [], [], {}
    for region in ["coquimbo", "maule"]:
        res, totals, mx, series, names = analyse(region)
        allres.append(res)
        allmax.append(mx)
        wins = list(windows(region))
        for w in [wins[3], wins[5]]:
            reg_idx[f"{region} | {w}"] = regional_index(totals, list(names.index), w)
        fig_cumulative(region, series, names)
        for w in [wins[3], wins[5]]:
            fig_distribution(region, totals, names, w)
            fig_pdf(region, totals, names, w)
            fig_timeseries(region, totals, names, w, res)
        for w in wins:
            pd.DataFrame({f"{n} [{c}]": totals[(c, w)] for c, n in names.items()}).to_csv(
                RES / f"{region}_window_totals_{slug(w)}.csv", index_label="year")
    res = pd.concat(allres)
    mx = pd.concat(allmax)
    res.to_csv(RES / "percentiles_by_station_window.csv", index=False)
    mx.to_csv(RES / "extremes_and_wetdays.csv", index=False)
    pd.DataFrame(reg_idx).round(3).to_csv(RES / "regional_spi.csv", index_label="year")
    fig_heatmap(res)
    fig_regional(reg_idx)
    pd.set_option("display.width", 250)
    print(res[["station", "window", "value_2026", "hist_median", "pct_of_1991_2020_median", "rank_wettest", "n_years",
               "empirical_pct", "gamma_pct", "gamma_pct_ci5", "lognorm_pct", "weibull_pct", "best_fit_aic",
               "spi_gamma", "gamma_return_period_yr", "sen_mm_per_decade", "mk_p", "trend_adj_pct",
               "pct_vs_2010_2025"]].to_string())
    print(mx.to_string())
    for k, s in reg_idx.items():
        print(k, round(s[2026], 2), "rank", int((s.drop(2026) > s[2026]).sum() + 1), "of", len(s),
              "top:", s.sort_values(ascending=False).head(4).round(2).to_dict())


if __name__ == "__main__":
    main()
