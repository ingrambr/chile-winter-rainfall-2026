"""Supplementary Materials: Tables S1-S6 from the pipeline outputs and Figures S1-S12, written as
paper/Supplementary-Materials-R1.md and converted to .docx with pandoc in the journal's layout
(the Word template is expected in paper/templates/).

  S1  quality control of the 2026 telemetry
  S2  telemetry against the DGA archive, 1 January-30 April 2026
  S3  sensitivity of the GEV return periods to the censoring threshold
  S4  AIC by station, distribution, window and duration
  S5  2026 sub-daily maxima against the SEE pluviograph records (Maule)
  S6  the 2026 storms

Author: Ben Ingram
"""
import importlib.util
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, PAPER = ROOT / "data", ROOT / "results", ROOT / "paper"
SUPP_FIG = "figures/supp"  # relative to PAPER

spec = importlib.util.spec_from_file_location("A", ROOT / "scripts" / "03_analysis.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)

NAMES = {"LA SERENA (ESCUELA AGRICOLA)": "La Serena (E.A.)", "SAN MANUEL EN PERQUILAUQUEN": "San Manuel",
         "COGOTI 18": "Cogotí 18", "ILLAPEL DGA": "Illapel DGA", "ARMERILLO DGA": "Armerillo DGA",
         "TALCA U.C.": "Talca U.C.", "VICUÑA (INIA)": "Almendral"}
REG = {"coquimbo": "Coquimbo", "maule": "Maule"}
WIN = {"jul-aug": "1 Jul–21 Aug", "apr-sep": "Rainy season", "annual": "Calendar year"}
DUR = {30: "30 min", 60: "1 h", 120: "2 h", 240: "4 h", 360: "6 h", 720: "12 h", 1440: "24 h"}


def nice(name):
    return NAMES.get(name, name.title().replace("Ñ", "ñ"))


def md_table(df, align=None):
    """Pipe table; column widths (separator dashes) follow the longest header word and the typical cell."""
    cols = list(df.columns)
    align = align or ["l"] + ["r"] * (len(cols) - 1)
    cells = df.astype(str).replace("nan", "")
    width = [max(int(1.5 * max(len(w) for w in c.split())) + 2, int(cells[c].str.len().quantile(0.9)), 5,
                 17 if c == "Station" else 0) for c in cols]
    dash = {"l": lambda n: ":" + "-" * n, "r": lambda n: "-" * n + ":", "c": lambda n: ":" + "-" * n + ":"}
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(dash[a](w) for a, w in zip(align, width)) + "|"]
    for _, r in cells.iterrows():
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def by_region(df, align):
    """One table per region (drops the Region column)."""
    out = []
    for reg, g in df.groupby("Region", sort=False):
        out += ["", div(TABCAP, f"*{reg}*"), "", md_table(g.drop(columns="Region"), align[1:])]
    return out


PB = '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```'

# MDPI (Applied Sciences) layout: paragraph styles from the journal's Word template (paper/templates).
TEMPLATE = PAPER / "templates" / "applsci-template.dot"
TEXT, FIG, FIGCAP, TABCAP = ("MDPI_3.2_text_no_indent", "MDPI_5.2_figure", "MDPI_5.1_figure_caption",
                             "MDPI_4.1_table_caption")


def div(style, text):
    """Pandoc custom-style block (the style must exist in the reference docx)."""
    return f'::: {{custom-style="{style}"}}\n{text}\n:::'


def mdpi_reference(out):
    """Reference docx for pandoc built from the MDPI Applied Sciences template: its styles, page setup, first-page
    logos and footer, and a running header reading "Supplementary Materials" instead of "FOR PEER REVIEW"."""
    import re
    import zipfile
    small = ('<w:style w:type="paragraph" w:customStyle="1" w:styleId="MDPI42tablebodysmall">'
             '<w:name w:val="MDPI_4.2_table_body_small"/><w:basedOn w:val="MDPI42tablebody"/><w:qFormat/>'
             '<w:pPr><w:spacing w:line="200" w:lineRule="atLeast"/></w:pPr><w:rPr><w:sz w:val="15"/>'
             '<w:szCs w:val="15"/></w:rPr></w:style>')
    zin = zipfile.ZipFile(TEMPLATE)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for n in zin.namelist():
            if n == "word/customizations.xml":
                continue
            s = zin.read(n)
            if n == "[Content_Types].xml":
                s = re.sub(rb'<Override PartName="/word/customizations.xml"[^>]*/>', b"", s)
                s = s.replace(b"template.main+xml", b"document.main+xml")
            elif n == "word/_rels/document.xml.rels":
                s = re.sub(rb'<Relationship [^>]*Target="customizations.xml"/>', b"", s)
            elif n == "word/document.xml":
                t = s.decode()
                sect = re.findall(r"<w:sectPr.*?</w:sectPr>", t, re.S)[-1]
                sect = re.sub(r"<w:lnNumType[^>]*/>|<w:bidi/>|<w:type [^>]*/>", "", sect)
                body = re.search(r"<w:body>.*</w:body>", t, re.S)
                s = (t[:body.start()] + "<w:body><w:p/>" + sect + "</w:body>" + t[body.end():]).encode()
            elif n == "word/header2.xml":
                s = s.replace(b"FOR PEER REVIEW", b"Supplementary Materials")
            elif n == "word/styles.xml":
                s = s.replace(b"</w:styles>", small.encode() + b"</w:styles>")
            z.writestr(n, s)


def mdpi_postprocess(docx):
    """Pandoc writes its own table style and 'Compact' cell paragraphs; switch them to the MDPI three-line table and
    a small MDPI table-body style."""
    import re
    import zipfile
    tmp = docx.with_suffix(".tmp")
    zin = zipfile.ZipFile(docx)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for n in zin.namelist():
            s = zin.read(n)
            if n == "word/document.xml":
                s = s.replace(b'<w:tblStyle w:val="Table" />', b'<w:tblStyle w:val="MDPI41threelinetable" />')
                s = s.replace(b'<w:tblStyle w:val="Table"/>', b'<w:tblStyle w:val="MDPI41threelinetable"/>')
                s = re.sub(rb'<w:pStyle w:val="Compact" ?/>', b'<w:pStyle w:val="MDPI42tablebodysmall" />', s)
            z.writestr(zin.getinfo(n), s)
    tmp.replace(docx)


def fmt_t(x, cap=True):
    if pd.isna(x):
        return "—"
    if cap and x >= 1000:
        return "> 1000"
    return f"{x:.0f}" if x >= 10 else f"{x:.1f}"


# ---------------------------------------------------------------- S1
def table_s1():
    m = pd.read_csv(DATA / "station_matches.csv", dtype={"hist_code": str})
    rows = []
    for reg in ["coquimbo", "maule"]:
        d = pd.read_csv(DATA / f"{reg}_2026_daily.csv", dtype={"station_code": str})
        d = d[(d.date >= "2026-01-01") & (d.date <= "2026-08-21")]
        s = pd.read_csv(DATA / f"{reg}_2026_30min.csv", dtype={"station_code": str})
        for code, g in d.groupby("station_code", sort=False):
            mm = m[m.hist_code == code].iloc[0]
            q = s[s.station_code == code].qc_flag.fillna("")
            src = g.source_best.value_counts()
            gap = g[g.gap_redistributed.astype(str) == "True"]
            rows.append({
                "Region": REG[reg], "Station": nice(g.station_name.iloc[0]),
                "Negative cumulative rows removed": int(mm.negative_cum_rows_dropped),
                "Spurious jumps removed": int(q.str.contains("spurious").sum()),
                "Gap records": int(q.str.contains("gap_accumulation").sum()),
                "Days with gap rain redistributed": len(gap),
                "Days from archive": int(src.get("historical_qc", 0)),
                "Days from telemetry": int(src.get("telemetry", 0)),
                "Days set to 0 mm": int(src.get("missing_all_dry_zero", 0)),
                "Suspect days removed": int(src.get("suspect_removed", 0)),
                "Missing days": int(src.get("missing", 0)),
                "Used in 2026": "no" if code in A.DROP_2026 else "yes",
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- S2
def table_s2():
    rows = []
    for reg in ["coquimbo", "maule"]:
        h = pd.read_csv(DATA / f"{reg}_historico.csv", dtype={"CODIGO ESTACION": str})
        h["date"] = pd.to_datetime(h["FECHA"], format="%d/%m/%Y")
        s = pd.read_csv(DATA / f"{reg}_2026_30min.csv", dtype={"station_code": str}, parse_dates=["datetime"])
        for code, g in s.groupby("station_code", sort=False):
            hh = h[(h["CODIGO ESTACION"] == code) & (h.date >= "2026-01-01")].set_index("date")["Precipitación_diaria"]
            r = {"Region": REG[reg], "Station": nice(g.station_name.iloc[0])}
            for off in (9, 8):
                d = g.set_index("datetime")["precip_mm"].shift(freq=f"{-off}h").resample("D").sum()
                j = pd.concat([hh.rename("h"), d.rename("t")], axis=1, join="inner")
                j = j[j.index <= hh.index.max()]
                if off == 9:
                    r.update({"Days ≥ 1 mm (archive)": int((j.h >= 1).sum()),
                              "Archive total (mm)": round(j.h.sum(), 1),
                              "Telemetry total (mm)": round(j.t.sum(), 1),
                              "Telemetry / archive (%)": round(100 * j.t.sum() / j.h.sum()) if j.h.sum() > 0 else "—",
                              "Abs. diff. 09:00 (mm)": round((j.h - j.t).abs().sum(), 1),
                              "r 09:00": f"{j.h.corr(j.t):.3f}" if j.h.std() > 0 else "—"})
                else:
                    r["Abs. diff. 08:00 (mm)"] = round((j.h - j.t).abs().sum(), 1)
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- S3
def table_s3():
    t = pd.read_csv(RES / "extremes_threshold_sensitivity.csv")
    t["Station"] = t.station.map(nice)
    t["Region"] = t.region.map(REG)
    t["Duration"] = t.duration_days.map({1: "1 day", 3: "3 days"})
    out = []
    for w in ["jul-aug", "apr-sep", "annual"]:
        x = t[t.window == w]
        tab = x[["Region", "Station", "Duration"]].copy()
        for u in (1, 5, 10):
            tab[f"u = {u} mm"] = x[f"T_gev_u{u}"].map(fmt_t)
        out.append((WIN[w], tab))
    return out


# ---------------------------------------------------------------- S4
def table_s4():
    f = pd.read_csv(RES / "rp_fit_metrics_station.csv")
    out = []
    order = ["gev", "gumbel", "lognormal", "gamma", "weibull"]
    lab = {"gev": "GEV", "gumbel": "Gumbel", "lognormal": "Log-normal", "gamma": "Gamma", "weibull": "Weibull"}
    for w in ["jul-aug", "apr-sep", "annual"]:
        x = f[f.window == w]
        rows = []
        for (reg, st, k), g in x.groupby(["region", "station", "duration_days"], sort=False):
            g = g.set_index("distribution")
            r = {"Region": REG[reg], "Station": nice(st), "Duration": f"{k} day" + ("s" if k > 1 else ""),
                 "n": int(g.n_years.iloc[0])}
            best = g.aic.idxmin()
            for dn in order:
                v = g.aic.get(dn, np.nan)
                r[lab[dn]] = "—" if pd.isna(v) else (f"**{v:.1f}**" if dn == best else f"{v:.1f}")
            rows.append(r)
        tab = pd.DataFrame(rows).sort_values(["Region", "Station", "Duration"], kind="stable")
        out.append((WIN[w], tab))
    return out


# ---------------------------------------------------------------- S5
def table_s5():
    b = pd.read_csv(RES / "idf_bridge_maule.csv")
    b = b[b.window.str.startswith("Jul")]
    tab = pd.DataFrame({
        "Station": b.station.map(nice),
        "Duration": b.duration_min.map(DUR),
        "2026 depth (mm)": b.depth_2026_mm.round(1),
        "SEE record": b.see_period.str.replace("-", "–") + " (" + b.see_years.astype(str) + ")",
        "SEE max (mm)": b.see_max_mm.round(1),
        "Rank of 2026": b.rank_vs_see.astype(int),
        "T Gumbel (90% CI), yr": [f"{fmt_t(t)} ({fmt_t(lo, cap=False)}–{fmt_t(hi, cap=False)})"
                                 for t, lo, hi in zip(b.gumbel_T, b.gumbel_T_ci5, b.gumbel_T_ci95)],
        "T GEV-LM, yr": b.gev_lmom_T.map(fmt_t),
        "100-yr IDF depth (mm)": b.idf_100yr_mm.round(1),
        "2026 / 100-yr": b.ratio_to_100yr.round(2),
    })
    return tab


# ---------------------------------------------------------------- S6
def table_s6():
    s = pd.read_csv(RES / "synoptic_storms_2026.csv")
    d = lambda x: pd.Timestamp(x).strftime("%-d %b")
    cat = lambda c: "—" if pd.isna(c) else ("< 1" if c == 0 else f"{int(c)}")
    tab = pd.DataFrame({
        "Region": s.region.map(REG),
        "Storm": [d(a) if a == b else (f"{pd.Timestamp(a).day}–{d(b)}" if a[:7] == b[:7] else f"{d(a)}–{d(b)}")
                  for a, b in zip(s.start, s.end)],
        "Total (mm)": s.regional_total_mm.round(0).astype(int),
        "Share (%)": s.share_of_jul1_aug21_pct.round(0).astype(int),
        "Peak day (mm)": [f"{v:.0f} ({d(p)})" for v, p in zip(s.peak_day_mm, s.peak_day)],
        "Peak IVT": [f"{v:.0f} ({abs(l):.1f}° S, {int(dd)}°)" for v, l, dd in
                     zip(s.ivt_peak, s.ivt_peak_lat, s.ivt_dir_from_deg)],
        "AR cat.": s.ar_category.map(cat),
        "AR days": s.ar_days.astype(int),
        "Cut-off low": [f"{abs(la):.0f}° S, {abs(lo):.0f}° W" if c else "—"
                        for c, la, lo in zip(s.col, s.col_lat, s.col_lon)],
        "Freezing level (m)": [f"{a:.0f} (min {b:.0f})" for a, b in zip(s.frz_inland_peakday_m, s.frz_inland_storm_min_m)],
        "Days ≥ peak IVT 1960–2025": s.ivt_peak_hist_days_exceeding.astype(int),
        "Type": s.type.str.replace("frontal/trough, no AR", "frontal trough, no AR"),
    })
    return tab


FIGS = [
    ("ts_coquimbo_jul", "S1", "July precipitation totals at the stations of the Coquimbo Region, 1960–2026. Bars: "
     "historical years (blue) and 2026 (orange). Dashed line: Sen–Theil trend; the slope (mm per decade), the "
     "Mann–Kendall p-value and the rank of 2026 among all years are given in each panel. \"2026: incomplete\": "
     "station excluded from the 2026 analyses (Section 2.2)."),
    ("ts_coquimbo_julaug", "S2", "As Figure S1, for the totals from 1 July to 21 August (Coquimbo Region)."),
    ("ts_maule_jul", "S3", "As Figure S1, for the July totals at the stations of the Maule group (13 stations in the "
     "Maule Region and Convento Viejo, O'Higgins Region)."),
    ("ts_maule_julaug", "S4", "As Figure S1, for the totals from 1 July to 21 August (Maule group)."),
    ("ecdf_coquimbo_jul", "S5", "Distribution of July precipitation totals at the stations of the Coquimbo Region. "
     "Points: historical years, with plotting position r/(N + 1). Line: fitted zero-inflated gamma distribution. "
     "Vertical line: 2026 total, labelled with its non-exceedance probability."),
    ("ecdf_coquimbo_julaug", "S6", "As Figure S5, for the totals from 1 July to 21 August (Coquimbo Region)."),
    ("ecdf_maule_jul", "S7", "As Figure S5, for the July totals (Maule group)."),
    ("ecdf_maule_julaug", "S8", "As Figure S5, for the totals from 1 July to 21 August (Maule group)."),
    ("rp_gev_jul-aug", "S9", "Return period of the largest 1-day and 3-day totals of 2026 between 1 July and 21 "
     "August, relative to the maxima of the same calendar window in each historical year: (a) Coquimbo; (b) Maule. "
     "Filled markers: GEV fitted by generalized maximum likelihood with censoring at 5 mm and the Martins–Stedinger "
     "prior; bars: 90% percentile bootstrap intervals (1000 resamples). Open markers: empirical return period "
     "(N + 1)/r. Hurtado (Coquimbo) is excluded from the analysis of maxima."),
    ("rp_gev_apr-sep", "S10", "As Figure S9, for the rainy season (1 April–30 September). The 2026 maxima cover "
     "1 April–21 August, so the 2026 season is incomplete."),
    ("rp_gev_annual", "S11", "As Figure S9, for the calendar year. The 2026 maxima are the largest 1-day and 3-day "
     "depths between 1 January and 21 August."),
    ("rp_compare_jul-aug", "S12", "Return period of the largest 1-day (a, c) and 3-day (b, d) totals of 2026 between "
     "1 July and 21 August under the five candidate distributions, each fitted by maximum likelihood with censoring "
     "at 5 mm (GEV: generalized maximum likelihood). Vertical bars: empirical return period (N + 1)/r. Return "
     "periods are capped at 1000 years."),
]


def main():
    s1, s2, s3, s4, s5, s6 = table_s1(), table_s2(), table_s3(), table_s4(), table_s5(), table_s6()
    outdir = RES / "supplement"
    outdir.mkdir(exist_ok=True)
    s1.to_csv(outdir / "table_s1_qc.csv", index=False)
    s2.to_csv(outdir / "table_s2_overlap.csv", index=False)
    s5.to_csv(outdir / "table_s5_idf.csv", index=False)
    s6.to_csv(outdir / "table_s6_storms.csv", index=False)

    L = [div("MDPI_1.1_article_type", "Supplementary Materials"), "",
         div("MDPI_1.2_title", "Was the July–August 2026 Rainfall in Central Chile Unprecedented? Station Records, "
             "Return Periods and Synoptic Drivers in the Coquimbo and Maule Regions"), "",
         div("MDPI_1.3_authornames", "Roberto Pizarro and Ben Ingram"), "",
         div(TEXT, "**Contents.** Figures S1–S4: station time series and trends. Figures S5–S8: distributions of the window "
         "totals. Figures S9–S11: GEV return periods of the 2026 maxima for three reference windows. Figure S12: "
         "return periods under the five candidate distributions. Tables S1–S2: quality control and validation of "
         "the 2026 telemetry. Table S3: sensitivity to the censoring threshold. Table S4: AIC values by station. "
         "Table S5: comparison with the SEE IDF records. Table S6: the 2026 storms."), "",
         div(TEXT, "Station names: La Serena (E.A.) = La Serena (Escuela Agrícola); San Manuel = San Manuel en Perquilauquén. "
         "The Maule group comprises 13 stations in the Maule Region and Convento Viejo (O'Higgins Region). Almendral, "
         "Convento Viejo and Bullileo Embalse are excluded from the 2026 analyses (Section 2.2), and Hurtado from the "
         "analysis of maxima."), ""]
    for f, n, cap in FIGS:
        w = "11cm" if f.startswith("rp_gev") else "17cm"
        L += [PB, "", div(FIG, f"![]({SUPP_FIG}/{f}.png){{width={w}}}"), "", div(FIGCAP, f"**Figure {n}.** {cap}"), ""]

    L += [PB, "",
          div(TABCAP, "**Table S1.** Quality control of the 2026 telemetry, 1 January–21 August 2026. Negative cumulative rows: "
          "30 min records with negative cumulative values (sensor faults), removed before differencing. Spurious "
          "jumps: an increase cancelled by an equal decrease, set to zero. Gap records: records that close a "
          "transmission gap longer than 3 h; the accumulated rain is redistributed over the gap's days in proportion "
          "to the mean daily rainfall at the other stations of the region. Days from archive: DGA archive values "
          "(1 January–30 April). Days set to 0 mm: missing days on which every other observed station in the region "
          "recorded < 1 mm. A day is valid only if at least 50% of it is recorded. In addition, small negative "
          "fluctuations were removed with a running maximum of the cumulative series."), "",
          *by_region(s1.rename(columns={"Negative cumulative rows removed": "Neg. cum. rows", "Spurious jumps removed": "Spurious jumps",
          "Gap records": "Gap records", "Days with gap rain redistributed": "Gap days", "Days from archive": "Archive days",
          "Days from telemetry": "Telemetry days", "Days set to 0 mm": "Days set to 0 mm", "Suspect days removed":
          "Suspect days", "Missing days": "Missing days", "Used in 2026": "Used in 2026"}), ["l", "l"] + ["r"] * 9 + ["c"]), "",
          div(TABCAP, "**Table S2.** Daily totals from the 2026 telemetry compared with the DGA archive over the overlap period "
          "(1 January–30 April 2026). Telemetry aggregated to days ending at 09:00 in the telemetry time stamps; "
          "Abs. diff.: sum of the absolute daily differences; r: Pearson correlation of the daily totals. The last "
          "column gives the same sum for days ending at 08:00. In Coquimbo the overlap falls in the dry season."), "",
          *by_region(s2, ["l", "l"] + ["r"] * 7), ""]
    L += [PB, "",
          div(TABCAP, "**Table S3.** Return period (years) of the largest 2026 1-day and 3-day totals under the GEV distribution "
          "censored at u = 1, 5 and 10 mm (the analyses use u = 5 mm).")]
    for w, tab in s3:
        for reg, g in tab.groupby("Region", sort=False):
            L += ["", div(TABCAP, f"*{w}, {reg}*"), "", md_table(g.drop(columns="Region"), ["l", "l", "r", "r", "r"])]
    L += ["", PB, "",
          div(TABCAP, "**Table S4.** AIC of the five candidate distributions fitted to the annual 1-day and 3-day maxima at each "
          "station (n: number of years). Bold: lowest AIC. The regional selection (Table 4) uses the AIC summed over "
          "all stations and both durations.")]
    for w, tab in s4:
        for reg, g in tab.groupby("Region", sort=False):
            L += ["", div(TABCAP, f"*{w}, {reg}*"), "", md_table(g.drop(columns="Region"), ["l", "l"] + ["r"] * 6)]
    L += ["", PB, "",
          div(TABCAP, "**Table S5.** Largest 2026 depths for durations of 30 min to 24 h (1 July–22 August; moving windows on the "
          "30 min telemetry with the Weiss correction) compared with the SEE pluviograph annual maxima at the Maule "
          "stations. Rank of 2026 among the SEE years plus 2026. T Gumbel: return period under the Gumbel "
          "distribution fitted by moments (method used by SEE for design), with the 90% percentile bootstrap "
          "interval (1000 resamples); T GEV-LM: GEV fitted by L-moments. > 1000: return period above 1000 years (the bounds of the Gumbel "
          "interval are given in full). 100-yr IDF depth: Gumbel 100-year depth."),
          "", md_table(s5, ["l", "l"] + ["r"] * 8), ""]
    L += [PB, "",
          div(TABCAP, "**Table S6.** The 2026 storms between 1 July and 21 August, defined as runs of days with regional mean "
          "rainfall ≥ 5 mm and a total ≥ 10 mm. Total and share: regional mean rainfall of the storm and its share "
          "of the 1 July–21 August total. Peak IVT (kg m⁻¹ s⁻¹) at the coastal points of the region, with latitude "
          "and direction from which the flux comes. AR category on the scale of Ralph et al. (2019); \"< 1\": AR "
          "conditions for less than 24 h. Cut-off low: position of the 500 hPa closed low when first detected. "
          "Freezing level: mean over the gauge area on the peak day (minimum during the storm), m a.s.l. Last "
          "numeric column: number of May–September days in 1960–2025 on which the daily maximum coastal IVT reached "
          "the 2026 storm peak."), "",
          *by_region(s6, ["l", "l", "r", "r", "r", "l", "c", "r", "l", "r", "r", "l"]), ""]

    md = PAPER / "Supplementary-Materials-R1.md"
    md.write_text("\n".join(L))
    out = PAPER / "Supplementary-Materials-R1.docx"
    ref = PAPER / "supp-reference-mdpi.docx"
    mdpi_reference(ref)
    subprocess.run(["pandoc", str(md), "-o", str(out), "--resource-path", str(PAPER), "--reference-doc", str(ref)],
                   check=True)
    mdpi_postprocess(out)
    print("wrote", md, out)


if __name__ == "__main__":
    main()
