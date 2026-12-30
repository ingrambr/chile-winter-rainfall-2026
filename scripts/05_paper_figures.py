"""Figures (vector PDF, English and Spanish) and the station table, from the outputs of
03_analysis.py, 04_extremes.py and 04b_regional_fit.py.

Outputs: paper/figures/{en,es}/*.pdf, paper/tables/stations.tex

Author: Ben Ingram
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox, blended_transform_factory

spec = importlib.util.spec_from_file_location("analysis", Path(__file__).with_name("03_analysis.py"))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)

PAPER = A.ROOT / "paper"
FULL, HALF = 6.85, 3.35  # inches: double- and single-column width (174 / 85 mm)
REGIONS = ["coquimbo", "maule"]
T_CAP = 1000
INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
MEAN_C = "#b4b3ae"  # faint grey: regional mean return period
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # categorical colours
DISTS = ["gev", "gumbel", "lognormal", "gamma", "weibull"]
MARK = dict(zip(DISTS, ["o", "s", "^", "D", "v"]))
METHODS = ["boot", "pboot", "profile", "models"]  # uncertainty intervals of 04b_regional_fit.py

plt.rcParams.update({
    "font.family": ["Liberation Sans", "DejaVu Sans"],  # Arial-metric "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "xtick.minor.width": 0.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.4, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.titleweight": "normal", "axes.titlecolor": INK, "axes.titlepad": 3, "pdf.fonttype": 42,
    "legend.frameon": False, "legend.handlelength": 1.6})

TXT = {
    "en": dict(
        months=["Jan", "Apr", "Jul", "Oct"], minmax="min–max", p1090="10th–90th percentile",
        p2575="25th–75th percentile", median="median", cum_y="Cumulative rainfall since 1 January (mm)",
        heat_cb="Empirical percentile of the 2026 total (0 = driest, 100 = wettest on record)",
        removed="incomplete", inc26="2026: incomplete", spi_y="SPI", rank="rank", of="of",
        win_jul="July", win_julaug="1 July–{d} August", total="Total (mm)", rain_mm="Rainfall (mm)",
        nonexc="Non-exceedance probability (%)", hist_years="historical years", gamma_fit="gamma fit",
        density="Probability density", hist_density="historical years (histogram)",
        dry="dry years", sen="Sen {s} mm/dec. (p = {p})", rank26="2026: rank {r}/{n}",
        lognormal="lognormal", gamma="gamma", weibull="Weibull", gev="GEV", gumbel="Gumbel",
        rp_x="Return period of the 2026 maximum (years)", d1="1-day maximum", d3="3-day maximum",
        ci="(90% CI)", emp="empirical", k1="1-day", k3="3-day", wins=["Apr", "May", "Jun", "Jul", "1–{d} Aug", "1 Jul–{d} Aug",
                                              "1 Jan–{d} Aug"],
        fit_of="{d} fit", best_leg="{d} fit (regional best)", mean_leg="geometric mean of the stations",
        mean_T="mean {v} yr", m_boot="non-parametric bootstrap", m_pboot="parametric bootstrap",
        m_profile="profile likelihood", m_models="range over the five distributions",
        int_leg="{d} fit, 90% interval: {m}", models_leg="{d} fit; bar: {m}"),
    "es": dict(
        months=["ene", "abr", "jul", "oct"], minmax="mín.–máx.", p1090="percentil 10–90",
        p2575="percentil 25–75", median="mediana", cum_y="Precipitación acumulada desde el 1 de enero (mm)",
        heat_cb="Percentil empírico del total de 2026 (0 = más seco, 100 = más lluvioso del registro)",
        removed="incompleto", inc26="2026: incompleto", spi_y="IPE", rank="lugar", of="de",
        win_jul="julio", win_julaug="1 de julio–{d} de agosto", total="Total (mm)",
        rain_mm="Precipitación (mm)", nonexc="Probabilidad de no excedencia (%)", hist_years="años históricos",
        gamma_fit="ajuste gamma", density="Densidad de probabilidad", hist_density="años históricos (histograma)",
        dry="años secos", sen="Sen {s} mm/déc. (p = {p})", rank26="2026: lugar {r}/{n}",
        lognormal="log-normal", gamma="gamma", weibull="Weibull", gev="GEV", gumbel="Gumbel",
        rp_x="Período de retorno del máximo de 2026 (años)", d1="máximo de 1 día", d3="máximo de 3 días",
        ci="(IC 90 %)", emp="empírico", k1="1 día", k3="3 días", wins=["abr", "may", "jun", "jul", "1–{d} ago", "1 jul–{d} ago",
                                              "1 ene–{d} ago"],
        fit_of="ajuste {d}", best_leg="ajuste {d} (mejor ajuste regional)", mean_leg="media regional (geométrica)",
        mean_T="media {v} años", m_boot="bootstrap no paramétrico", m_pboot="bootstrap paramétrico",
        m_profile="verosimilitud perfil", m_models="rango entre las cinco distribuciones",
        int_leg="ajuste {d}, intervalo 90 %: {m}", models_leg="ajuste {d}; barra: {m}"),
}


def num(x, d, lang, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    s = s.replace("-", "−")
    return s.replace(".", ",") if lang == "es" else s


def label(name):
    return A.short(name).replace(" Dga", " DGA")


def end_day(region):
    return int(A.END[region][3:])


def save(fig, lang, name):
    out = PAPER / "figures" / lang
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def grid(n, row_h=1.25):
    ncol = 5
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(FULL, row_h * nrow + 0.35), squeeze=False)
    spare = list(axes.flat[n:])
    for ax in spare:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.yaxis.set_tick_params(labelleft=True)
    return fig, axes, list(axes.flat[:n]), spare


def below(fig, axes, xlabel=None, handles=None, labels=None, ncol=None):
    """Shared x label and/or legend stacked directly under the lowest axes (fig coords)."""
    r = fig.canvas.get_renderer()
    y = min(ax.get_tightbbox(r).transformed(fig.transFigure.inverted()).y0 for ax in np.ravel(axes))
    if xlabel:
        fig.text(0.5, y - 0.04 / fig.get_figheight(), xlabel, ha="center", va="top", fontsize=7)
        y -= 0.17 / fig.get_figheight()
    if handles:
        return fig.legend(handles, labels, loc="upper center", ncol=ncol or len(labels), bbox_to_anchor=(0.5, y),
                          columnspacing=1.2)


def grid_legend(fig, axes, spare, handles, labels, xlabel=None):
    if spare:  # put the legend in the first empty panel
        spare[0].legend(handles, labels, loc="center", fontsize=6.5)
        below(fig, axes[-1, :len(axes[-1]) - len(spare)], xlabel)
    else:
        below(fig, axes[-1], xlabel, handles, labels)


def full_legend(axes):
    """Legend entries from the panel that has the most (a panel without a 2026 value lacks that entry)."""
    return max((ax.get_legend_handles_labels() for ax in axes), key=lambda hl: len(hl[1]))


def ylabel_mid(fig, axes, text):
    fig.supylabel(text, fontsize=7, x=0.0)


def panel_title(ax, text):
    """Station name above a small-multiple panel (not a lettered subplot label)."""
    ax.set_title(text, loc="left", fontsize=7, pad=2)


def panel_label(ax, text, pad=3):
    """Lettered subplot label centred below its axis, under the tick labels and x label. The position is
    resolved at draw time, so tight_layout / bbox_inches='tight' / below() all see it."""
    def anchor(renderer):
        y0 = ax.bbox.y0
        xb = ax.xaxis.get_tightbbox(renderer)
        if xb is not None and xb.height > 0:
            y0 = min(y0, xb.y0)
        return Bbox.from_extents(ax.bbox.x0, y0, ax.bbox.x1, ax.bbox.y1)
    ax.annotate(text, xy=(0.5, 0), xycoords=anchor, xytext=(0, -pad), textcoords="offset points",
                ha="center", va="top", fontsize=7, color=INK, annotation_clip=False)


# ---------------------------------------------------------------- totals
def totals(region, wslug):
    df = pd.read_csv(A.RES / f"{region}_window_totals_{wslug}.csv", index_col="year")
    return {c.rsplit(" [", 1)[1].rstrip("]"): (c.rsplit(" [", 1)[0], df[c]) for c in df.columns}


def wslugs(region):
    return {"jul": "jul", "julaug": f"jul1-aug{end_day(region)}"}


def fig_fan(region, lang, series, names):
    t = TXT[lang]
    end = pd.Timestamp(f"2026-{A.END[region]}")
    codes = list(series)
    fig, axes, used, spare = grid(len(codes))
    for ax, c in zip(used, codes):
        s = series[c]
        curves = {}
        for y in sorted(set(s.index.year)):
            v = s.reindex(pd.date_range(f"{y}-01-01", f"{y}-12-31"))
            if y < 2026 and v.notna().mean() < A.MIN_COMPLETE:
                continue
            curves[y] = v.fillna(0).cumsum().values[:365]
        hist = pd.DataFrame({y: v for y, v in curves.items() if y < 2026}, index=np.arange(1, 366))
        q = hist.quantile([0, .1, .25, .5, .75, .9, 1], axis=1).T
        x = q.index
        ax.fill_between(x, q[0], q[1], color=A.SEQ[0], lw=0, label=t["minmax"])
        ax.fill_between(x, q[.1], q[.9], color=A.SEQ[1], lw=0, label=t["p1090"])
        ax.fill_between(x, q[.25], q[.75], color=A.SEQ[2], lw=0, label=t["p2575"])
        ax.plot(x, q[.5], color=A.SEQ[4], lw=0.9, label=t["median"])
        nd = (end - pd.Timestamp("2026-01-01")).days + 1
        ax.plot(x[:nd], curves[2026][:nd], color=A.ORANGE, lw=1.4, label="2026")
        panel_title(ax, f"{label(names[c])} (n = {hist.shape[1]})")
        ax.set_xticks([1, 91, 182, 274], t["months"])
        ax.set_xlim(1, 365)
        ax.set_ylim(0, None)
    ylabel_mid(fig, axes, t["cum_y"])
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    grid_legend(fig, axes, spare, *used[0].get_legend_handles_labels())
    save(fig, lang, f"fan_{region}")


def fig_heatmap(lang):
    t = TXT[lang]
    res = pd.read_csv(A.RES / "percentiles_by_station_window.csv", dtype={"station_code": str})
    fig, axes = plt.subplots(2, 1, figsize=(FULL, 5.8), gridspec_kw={"hspace": 0.3, "height_ratios": [10, 14]})
    for ax, region in zip(axes, REGIONS):
        d = res[res.region == region]
        wins = list(A.windows(region))
        st = list(dict.fromkeys(d.station))
        m = d.pivot(index="station", columns="window", values="empirical_pct").loc[st, wins]
        rk = d.pivot(index="station", columns="window", values="rank_wettest").loc[st, wins]
        ny = d.pivot(index="station", columns="window", values="n_years").loc[st, wins]
        ax.imshow(m.values, cmap=A.DIV, vmin=0, vmax=100, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.values[i, j]
                lab = t["removed"] if np.isnan(v) else f"{v:.0f}  ({int(rk.values[i, j])}/{int(ny.values[i, j]) + 1})"
                ax.text(j, i, lab, ha="center", va="center", fontsize=5.8, linespacing=0.9,
                        color="white" if (v > 85 or v < 12) else INK)
        ax.set_xticks(range(len(wins)), [w.format(d=end_day(region)) for w in t["wins"]])
        ax.set_yticks(range(len(st)), [label(s) for s in st])
        ax.tick_params(length=0)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xticks(np.arange(-.5, len(wins)), minor=True)
        ax.set_yticks(np.arange(-.5, len(st)), minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color=BG, lw=1.5)
        ax.xaxis.tick_top()
        panel_label(ax, f"({'ab'[REGIONS.index(region)]}) {region.title()}")
    sm = plt.cm.ScalarMappable(cmap=A.DIV, norm=plt.Normalize(0, 100))
    cb = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.03, pad=0.06, aspect=60)
    cb.set_label(t["heat_cb"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    save(fig, lang, "heatmap")


def fig_spi(lang):
    """Regional SPI per window, with the number of stations contributing each year (grey strip under each
    panel) and winters with June-August ONI >= +1.0 (strong El Nino) marked by a triangle."""
    t = TXT[lang]
    spi = pd.read_csv(A.RES / "regional_spi.csv", index_col="year")
    oni = pd.read_csv(A.DATA / "oni.ascii.txt", sep=r"\s+")
    jja = oni[oni.SEAS == "JJA"].set_index("YR").ANOM
    keys = [(r, w) for r in REGIONS for w in ("jul", "julaug")]
    fig, axes = plt.subplots(8, 1, figsize=(FULL, 7.4), sharex=True,
                             gridspec_kw={"height_ratios": [3, 0.75] * 4})
    for i, (region, w) in enumerate(keys):
        ax, axn = axes[2 * i], axes[2 * i + 1]
        win = A.windows(region)
        wname = list(win)[3] if w == "jul" else list(win)[5]
        col = f"{region} | {wname}"
        s = spi[col].dropna()
        tot = pd.read_csv(A.RES / f"{region}_window_totals_{A.slug(wname)}.csv", index_col="year")
        n = tot.notna().sum(axis=1).reindex(s.index)
        cols = [A.ORANGE if y == 2026 else (A.BLUE if v >= 0 else "#e98a7f") for y, v in s.items()]
        ax.bar(s.index, s.values, color=cols, width=0.75, lw=0)
        ax.axhline(0, color=INK2, lw=0.5)
        nino = [y for y in s.index if jja.get(y, -9) >= 1.0]
        ytop = ax.get_ylim()[1]
        ax.plot(nino, [ytop * 0.97] * len(nino), "v", ms=3.2, color=INK, ls="none")
        rank = int((s.drop(2026) > s[2026]).sum() + 1)
        wl = t["win_jul"] if w == "jul" else t["win_julaug"].format(d=end_day(region))
        panel_label(axn, f"({'abcd'[i]}) {region.title()}, {wl}")
        ax.text(2026.6, s[2026], f"{num(s[2026], 2, lang, sign=True)}\n{t['rank']} {rank} {t['of']} {len(s)}",
                fontsize=6, color=INK, va="center", ha="left")
        ax.set_ylabel(t["spi_y"])
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 0, lang)))
        axn.bar(n.index, n.values, color="#b4b3ae", width=0.75, lw=0)
        axn.set_ylim(0, tot.shape[1])
        axn.set_yticks([0, tot.shape[1]])
        axn.set_ylabel("n", rotation=0, ha="right", va="center")
        axn.grid(False)
        axn.tick_params(labelbottom=True)
    axes[-1].set_xlim(spi.index.min() - 1, 2032)
    axes[-1].set_xticks(range(1960, 2030, 10))
    fig.legend([Line2D([], [], marker="v", color=INK, ls="none", ms=4),
                plt.Rectangle((0, 0), 1, 1, color="#b4b3ae")],
               ["June–August ONI ≥ +1.0 (strong El Niño)", "n: stations contributing to the regional SPI"],
               loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(h_pad=0.3, rect=(0, 0.03, 1, 1))
    save(fig, lang, "spi")


def fig_timeseries(region, w, lang):
    t = TXT[lang]
    res = pd.read_csv(A.RES / "percentiles_by_station_window.csv", dtype={"station_code": str})
    wname = list(A.windows(region))[3 if w == "jul" else 5]
    tots = totals(region, wslugs(region)[w])
    fig, axes, used, spare = grid(len(tots), row_h=1.2)
    for ax, (code, (name, tot)) in zip(used, tots.items()):
        x26 = tot.get(2026, np.nan)
        tot = tot.dropna()
        hist = tot[tot.index < 2026]
        ax.bar(hist.index, hist.values, width=0.8, color=A.BLUE, lw=0)
        if not np.isnan(x26):
            ax.bar([2026], [x26], width=0.8, color=A.ORANGE, lw=0)
        sl = A.sen_slope(hist)
        yrs = np.array([hist.index.min(), 2025])
        ax.plot(yrs, hist.median() + sl * (yrs - np.median(hist.index)), color=INK, lw=0.7, ls="--")
        rr = res[(res.station_code == code) & (res.window == wname)].iloc[0]
        ax.text(0.02, 0.98, t["sen"].format(s=num(rr.sen_mm_per_decade, 0, lang, sign=True), p=num(rr.mk_p, 2, lang))
                + "\n" + (t["inc26"] if np.isnan(x26) else t["rank26"].format(r=int(rr.rank_wettest), n=rr.n_years + 1)),
                transform=ax.transAxes, va="top", fontsize=5.5, color=INK2, linespacing=1.2,
                bbox=dict(boxstyle="square,pad=0.15", fc=BG, ec="none", alpha=0.85))
        panel_title(ax, label(name))
        ax.set_xlim(1958, 2028)
        ax.set_xticks([1960, 1990, 2020])
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(tot.max() * 1.42, 1))
    ylabel_mid(fig, axes, t["rain_mm"])
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    if spare:
        h = [plt.Rectangle((0, 0), 1, 1, color=A.BLUE), plt.Rectangle((0, 0), 1, 1, color=A.ORANGE),
             Line2D([], [], color=INK, lw=0.7, ls="--")]
        spare[0].legend(h, [t["hist_years"], "2026", "Sen"], loc="center")
    save(fig, lang, f"ts_{region}_{w}")


def fig_ecdf(region, w, lang):
    t = TXT[lang]
    tots = totals(region, wslugs(region)[w])
    fig, axes, used, spare = grid(len(tots), row_h=1.25)
    for ax, (code, (name, tot)) in zip(used, tots.items()):
        hist = tot.loc[:2025].dropna().sort_values()
        x26, n = tot[2026], len(hist)
        ax.scatter(hist.values, 100 * np.arange(1, n + 1) / (n + 1), s=5, color=A.BLUE, lw=0, zorder=3,
                   label=t["hist_years"])
        pos = hist[hist > 0.1]
        p0 = 1 - len(pos) / n
        prm = stats.gamma.fit(pos, floc=0)
        xx = np.linspace(0, np.nanmax([hist.max(), x26]) * 1.08, 300)
        ax.plot(xx, 100 * (p0 + (1 - p0) * stats.gamma.cdf(xx, *prm)), color=A.SEQ[4], lw=0.9, label=t["gamma_fit"])
        if np.isnan(x26):
            ax.text(0.97, 0.08, t["inc26"], transform=ax.transAxes, ha="right", fontsize=6, color=INK2)
        else:
            F = p0 + (1 - p0) * stats.gamma.cdf(x26, *prm)
            ax.axvline(x26, color=A.ORANGE, lw=1.1, label="2026")
            right = x26 > xx.max() * 0.6
            ax.text(x26, 8, f"{num(100 * F, 1, lang)} % " if right else f" {num(100 * F, 1, lang)} %",
                    color=INK, fontsize=6, ha="right" if right else "left")
        panel_title(ax, label(name))
        ax.set_ylim(0, 100)
        ax.set_xlim(0, xx.max())
    ylabel_mid(fig, axes, t["nonexc"])
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    grid_legend(fig, axes, spare, *full_legend(used), xlabel=t["total"])
    save(fig, lang, f"ecdf_{region}_{w}")


def fig_pdf(region, w, lang):
    t = TXT[lang]
    tots = totals(region, wslugs(region)[w])
    fits = [(t["gamma"], stats.gamma, A.SEQ[4], "-"), (t["lognormal"], stats.lognorm, CAT[2], "--"),
            (t["weibull"], stats.weibull_min, "#6250d6", ":")]
    fig, axes, used, spare = grid(len(tots), row_h=1.25)
    for ax, (code, (name, tot)) in zip(used, tots.items()):
        hist = tot.loc[:2025].dropna()
        x26 = tot[2026]
        pos = hist[hist > 0.1]
        p0 = 1 - len(pos) / len(hist)
        xmax = np.nanmax([hist.max(), x26]) * 1.08
        ax.hist(pos, bins=np.linspace(0, hist.max() * 1.0001, 16), density=True, weights=np.full(len(pos), 1 - p0),
                color=A.SEQ[1], edgecolor=BG, lw=0.5, label=t["hist_density"])
        xx = np.linspace(xmax / 600, xmax, 600)
        for lab, dist, col, ls in fits:
            prm = dist.fit(pos, floc=0)
            ax.plot(xx, (1 - p0) * dist.pdf(xx, *prm), color=col, lw=1.0, ls=ls, label=lab)
        if np.isnan(x26):
            ax.text(0.97, 0.80, t["inc26"], transform=ax.transAxes, ha="right", fontsize=5.5, color=INK2)
        else:
            ax.axvline(x26, color=A.ORANGE, lw=1.1, label="2026")
        ax.set_ylim(0, ax.get_ylim()[1])
        ax.set_xlim(0, xmax)
        ax.set_yticklabels([])
        panel_title(ax, label(name))
        if p0 > 0:
            ax.text(0.98, 0.97, f"{t['dry']}: {100 * p0:.0f} %", transform=ax.transAxes, ha="right", va="top",
                    fontsize=5.5, color=INK2)
    ylabel_mid(fig, axes, t["density"])
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    grid_legend(fig, axes, spare, *full_legend(used), xlabel=t["total"])
    save(fig, lang, f"pdf_{region}_{w}")


# ---------------------------------------------------------------- extremes
LOG_TICKS = [1, 2, 5, 10, 25, 50, 100, 250, T_CAP]


def log_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(0.9, T_CAP * 1.5)
    ax.set_xticks(LOG_TICKS, [str(v) for v in LOG_TICKS[:-1]] + [f"≥{T_CAP}"])
    ax.minorticks_off()
    ax.grid(axis="y", visible=False)


def fig_rp(ext, dname, window, lang):
    t = TXT[lang]
    d0 = ext[(ext.distribution == dname) & (ext.window == window)]
    n = [d0[d0.region == r].station.nunique() for r in REGIONS]
    fig, axes = plt.subplots(2, 1, figsize=(HALF, 0.205 * sum(n) + 1.5), sharex=True,
                             gridspec_kw={"height_ratios": n})
    for i, (ax, region) in enumerate(zip(axes, REGIONS)):
        d = d0[d0.region == region]
        labs = sorted(d.station.unique(), key=label)
        for k, col, mk, off in [(1, A.BLUE, "o", -0.17), (3, A.ORANGE, "D", 0.17)]:
            dd = d[d.duration_days == k].set_index("station").reindex(labs)
            y = np.arange(len(labs)) + off
            ax.hlines(y, dd.T_ci5.clip(1, T_CAP), dd.T_ci95.clip(1, T_CAP), color=col, lw=0.8, zorder=2)
            ax.scatter(dd["T"].clip(upper=T_CAP), y, color=col, marker=mk, s=14, edgecolor=BG, lw=0.4, zorder=4,
                       label=f"{t['d1' if k == 1 else 'd3']} {t['ci']}")
            ax.scatter(dd.empirical_T, y, facecolor="none", edgecolor=INK2, marker=mk, s=11, lw=0.5, zorder=3,
                       label=f"{t['emp']}, {t[f'k{k}']}")
        log_axis(ax)
        ax.set_yticks(range(len(labs)), [label(s) for s in labs])
        ax.set_ylim(len(labs) - 0.5, -0.6)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelbottom=True)
        panel_label(ax, f"({'ab'[i]}) {region.title()}")
    axes[-1].set_xlabel(t["rp_x"])
    fig.tight_layout(h_pad=0.5)
    h, l = axes[0].get_legend_handles_labels()
    order = [0, 2, 1, 3]
    below(fig, axes, None, [h[j] for j in order], [l[j] for j in order], ncol=2)
    save(fig, lang, f"rp_{dname}_{window}")


def fig_rp_compare(ext, window, lang):
    t = TXT[lang]
    d0 = ext[ext.window == window]
    n = [d0[d0.region == r].station.nunique() for r in REGIONS]
    fig, axes = plt.subplots(2, 2, figsize=(FULL, 0.2 * sum(n) + 1.5), sharex=True,
                             gridspec_kw={"height_ratios": n})
    offs = np.linspace(-0.28, 0.28, len(DISTS))
    for i, region in enumerate(REGIONS):
        d = d0[d0.region == region]
        labs = sorted(d.station.unique(), key=label)
        for j, k in enumerate((1, 3)):
            ax = axes[i, j]
            for dn, col, off in zip(DISTS, CAT, offs):
                dd = d[(d.duration_days == k) & (d.distribution == dn)].set_index("station").reindex(labs)
                ax.scatter(dd["T"].clip(upper=T_CAP), np.arange(len(labs)) + off, color=col, marker=MARK[dn], s=15,
                           lw=0.3, edgecolor=BG, zorder=4, label=t[dn])
            emp = d[(d.duration_days == k) & (d.distribution == "gev")].set_index("station").reindex(labs)
            ax.scatter(emp.empirical_T, np.arange(len(labs)), marker="|", color=INK, s=40, lw=0.9, zorder=3,
                       label=t["emp"])
            for yy in np.arange(len(labs) - 1) + 0.5:
                ax.axhline(yy, color=GRID, lw=0.4)
            log_axis(ax)
            ax.set_yticks(range(len(labs)), [label(s) for s in labs] if j == 0 else [])
            ax.set_ylim(len(labs) - 0.5, -0.6)
            ax.tick_params(axis="y", length=0)
            ax.tick_params(axis="x", labelbottom=True)
            panel_label(ax, f"({'abcd'[2 * i + j]}) {region.title()}, {t['d1' if k == 1 else 'd3']}")
    for ax in axes[-1]:
        ax.set_xlabel(t["rp_x"])
    fig.tight_layout(h_pad=0.5, w_pad=0.6)
    h, l = axes[0, 0].get_legend_handles_labels()
    below(fig, axes, None, h, l)
    save(fig, lang, f"rp_compare_{window}")


# ---------------------------------------------------------------- one distribution per region (04b)
def fmt_T(v, lang):
    return num(v, 1 if v < 10 else 0, lang)


def ci_bars(ax, y, lo, hi, color, lw=0.8):
    """Horizontal interval clipped to [1, T_CAP]; an arrowhead at T_CAP marks an interval that runs past it."""
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    ax.hlines(y, np.clip(lo, 1, T_CAP), np.clip(hi, 1, T_CAP), color=color, lw=lw, zorder=2)
    over = hi > T_CAP
    if over.any():
        ax.scatter(np.full(over.sum(), T_CAP), y[over], marker=">", s=10, color=color, lw=0, zorder=3)


def fig_rp_best(best, means, window, lang, method=None):
    """Return period of the 2026 maxima under one distribution per region (lowest summed AIC over all the
    region's stations and both durations). method=None: point estimates; one of METHODS: with that 90 %
    interval; "ci": all four intervals side by side. Faint grey line: regional (geometric) mean of T."""
    t = TXT[lang]
    d0 = best[best.window == window]
    n = [d0[d0.region == r].station.nunique() for r in REGIONS]
    row_h = 0.32 if method == "ci" else 0.2
    fig, axes = plt.subplots(2, 2, figsize=(FULL, row_h * sum(n) + 1.6), sharex=True,
                             gridspec_kw={"height_ratios": n})
    offs = dict(zip(METHODS, np.linspace(-0.3, 0.3, len(METHODS))))
    used = []
    for i, region in enumerate(REGIONS):
        d = d0[d0.region == region]
        labs = sorted(d.station.unique(), key=label)
        for j, k in enumerate((1, 3)):
            ax = axes[i, j]
            dd = d[d.duration_days == k].set_index("station").reindex(labs)
            dn = dd.distribution.dropna().iloc[0]
            col, y, T = CAT[DISTS.index(dn)], np.arange(len(labs)), dd["T"].clip(upper=T_CAP)
            if dn not in used:
                used.append(dn)
            gm = means.loc[(region, window, k)]
            ax.axvline(gm, color=MEAN_C, lw=0.9, zorder=1)
            ax.text(gm, 1.0, t["mean_T"].format(v=fmt_T(gm, lang)), fontsize=5.5, color=INK2, ha="center",
                    va="bottom", transform=blended_transform_factory(ax.transData, ax.transAxes))
            if method == "ci":
                for m, c in zip(METHODS, CAT):
                    ci_bars(ax, y + offs[m], dd[f"T_{m}_lo"], dd[f"T_{m}_hi"], c, lw=1.0)
                    ax.scatter(T, y + offs[m], color=c, s=7, lw=0.3, edgecolor=BG, zorder=4)
            else:
                if method:
                    ci_bars(ax, y, dd[f"T_{method}_lo"], dd[f"T_{method}_hi"], col)
                ax.scatter(T, y, color=col, marker=MARK[dn], s=15, lw=0.3, edgecolor=BG, zorder=4)
            ax.scatter(dd.empirical_T, y, marker="|", color=INK, s=40 if method != "ci" else 60, lw=0.9, zorder=3)
            for yy in np.arange(len(labs) - 1) + 0.5:
                ax.axhline(yy, color=GRID, lw=0.4)
            log_axis(ax)
            ax.set_yticks(y, [label(s) for s in labs] if j == 0 else [])
            ax.set_ylim(len(labs) - 0.5, -0.6)
            ax.tick_params(axis="y", length=0)
            ax.tick_params(axis="x", labelbottom=True)
            panel_label(ax, f"({'abcd'[2 * i + j]}) {region.title()}, {t['d1' if k == 1 else 'd3']}, "
                            f"{t['fit_of'].format(d=t[dn])}")
    for ax in axes[-1]:
        ax.set_xlabel(t["rp_x"])
    fig.tight_layout(h_pad=0.5, w_pad=0.6)
    emp = Line2D([], [], color=INK, marker="|", ls="none", markersize=6, markeredgewidth=0.9)
    mean = Line2D([], [], color=MEAN_C, lw=0.9)
    if method == "ci":
        h = [Line2D([], [], color=c, lw=1.0, marker="o", markersize=2.6, markeredgecolor=BG, markeredgewidth=0.3)
             for c in CAT[:len(METHODS)]]
        lab = [t[f"m_{m}"] for m in METHODS]
        h, lab, ncol = h + [emp, mean], lab + [t["emp"], t["mean_leg"]], 3
    else:
        h = [Line2D([], [], color=CAT[DISTS.index(dn)], marker=MARK[dn], markersize=4, markeredgecolor=BG,
                    markeredgewidth=0.3, lw=0.8 if method else 0, ls="-" if method else "none") for dn in used]
        key = {None: "best_leg", "models": "models_leg"}.get(method, "int_leg")
        lab = [t[key].format(d=t[dn], m=t.get(f"m_{method}", "")) for dn in used]
        h, lab, ncol = h + [emp, mean], lab + [t["emp"], t["mean_leg"]], len(used) + 2
    r = fig.canvas.get_renderer()
    for nc in range(ncol, 0, -1):  # fewest legend rows that still fit the figure width
        leg = below(fig, axes, None, h, lab, ncol=nc)
        if leg.get_window_extent(r).width <= fig.bbox.width or nc == 1:
            break
        leg.remove()
    save(fig, lang, f"rp_best_{window}" + (f"_{method}" if method else ""))


# ---------------------------------------------------------------- table
def dms(s):
    s = str(s).strip().zfill(7)
    return int(s[:3]) + int(s[3:5]) / 60 + int(s[5:7]) / 3600


def station_table():
    res = pd.read_csv(A.RES / "percentiles_by_station_window.csv", dtype={"station_code": str})
    res = res[res.window == "Jul"]
    rows = []
    for region in REGIONS:
        h = pd.read_csv(A.DATA / f"{region}_historico.csv", dtype={"CODIGO ESTACION": str},
                        usecols=["CODIGO ESTACION", "LAT", "LONG", "ALTITUD"]).drop_duplicates("CODIGO ESTACION")
        h = h.set_index("CODIGO ESTACION")
        rows.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{region.title()}}}}}\\")
        for _, r in res[res.region == region].iterrows():
            m = h.loc[r.station_code]
            nm = label(r.station).replace("&", r"\&")
            note = r"$^{a}$" if r.station_code == "07320004" else (r"$^{b}$" if r.station_code == "04323007" else "")
            note += r"$^{c}$" if r.station_code == "04502005" else ""
            rows.append(f"{nm}{note} & {r.station_code} & {dms(m.LAT):.2f} & {dms(m.LONG):.2f} & "
                        f"{int(m.ALTITUD)} & {r.first_year}--2025 ({r.n_years}) \\\\")
    out = PAPER / "tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / "stations.tex").write_text("\n".join(rows) + "\n")


def main():
    ext = pd.read_csv(A.RES / "extremes_return_periods.csv", dtype={"station_code": str})
    best = pd.read_csv(A.RES / "rp_best_fit.csv", dtype={"station_code": str})
    mr = pd.read_csv(A.RES / "rp_regional_mean.csv")
    means = mr.set_index(["region", "window", "duration_days"]).apply(lambda r: r[f"mean_{r.plotted}"], axis=1)
    station_table()
    data = {r: A.load(r) for r in REGIONS}
    for lang in TXT:
        for region in REGIONS:
            fig_fan(region, lang, *data[region])
            for w in ("jul", "julaug"):
                fig_timeseries(region, w, lang)
                fig_ecdf(region, w, lang)
                fig_pdf(region, w, lang)
        fig_heatmap(lang)
        fig_spi(lang)
        for window in ("jul-aug", "apr-sep", "annual"):
            fig_rp_compare(ext, window, lang)
            for dname in DISTS:
                fig_rp(ext, dname, window, lang)
            for method in [None] + METHODS + ["ci"]:
                fig_rp_best(best, means, window, lang, method)


if __name__ == "__main__":
    main()
