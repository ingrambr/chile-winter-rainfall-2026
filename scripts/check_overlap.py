"""Compare the 2026 telemetry aggregated to daily totals with the DGA archive over the
January-April 2026 overlap, for several day-boundary offsets.

Author: Ben Ingram
"""
import pandas as pd

rows = []
for reg in ["coquimbo", "maule"]:
    h = pd.read_csv(f"data/{reg}_historico.csv", dtype={"CODIGO ESTACION": str})
    h["date"] = pd.to_datetime(h["FECHA"], format="%d/%m/%Y")
    s = pd.read_csv(f"data/{reg}_2026_30min.csv", dtype={"station_code": str}, parse_dates=["datetime"])
    for code, g in s.groupby("station_code"):
        hh = h[(h["CODIGO ESTACION"] == code) & (h.date >= "2026-01-01")].set_index("date")["Precipitación_diaria"]
        for off in [0, 7, 8, 9, 10, -16]:  # window [D+off h, D+1+off h) labelled D
            d = g.set_index("datetime")["precip_mm"].shift(freq=f"{-off}h").resample("D").sum()
            j = pd.concat([hh.rename("h"), d.rename("new")], axis=1, join="inner")
            j = j[j.index <= hh.index.max()]
            rows.append(dict(region=reg, code=code, name=g.station_name.iloc[0], offset=off, n=len(j),
                             hist_tot=j.h.sum(), new_tot=round(j.new.sum(), 1),
                             abs_err=round((j.h - j.new).abs().sum(), 1), corr=round(j.h.corr(j.new), 3)))
print(pd.DataFrame(rows).to_string())
