"""Daily precipitation table for 2026: one row per day (1 January-21 August 2026), one column per station.

Values are the daily totals used in the analysis (precip_best_mm from 02_daily_2026.py): the DGA archive
where it exists (January-April), otherwise the quality-controlled telemetry. A day runs from 09:00 to
09:00 of the next day and is labelled with its first date. Missing days are left empty. Almendral is
left out: its 2026 file comes from the Vicuña (INIA) gauge, a different instrument and site.

Outputs: data/precipitation_daily_2026.csv (mm, two decimals: some gauges record 0.25 mm steps), data/stations_2026.csv (station metadata and notes)

Author: Ben Ingram
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
START, END = "2026-01-01", "2026-08-21"  # last day complete at every station
EXCLUDE = {"04323007"}  # Almendral (2026 file is Vicuña INIA)

NAMES = {
    "COCHIGUAZ": "Cochiguaz", "COGOTI 18": "Cogotí 18", "HUINTIL": "Huintil", "HURTADO": "Hurtado",
    "ILLAPEL DGA": "Illapel DGA", "LA ORTIGA": "La Ortiga", "LA PLACILLA": "La Placilla",
    "LA SERENA (ESCUELA AGRICOLA)": "La Serena (Escuela Agrícola)", "LAS RAMADAS": "Las Ramadas",
    "ANCOA EMBALSE": "Ancoa Embalse", "ARMERILLO DGA": "Armerillo DGA", "BULLILEO EMBALSE": "Bullileo Embalse",
    "COLORADO": "Colorado", "CONVENTO VIEJO": "Convento Viejo", "DIGUA EMBALSE": "Digua Embalse",
    "LOS QUEÑES": "Los Queñes", "MELOZAL": "Melozal", "PARRAL": "Parral", "PENCAHUE": "Pencahue",
    "POTRERO GRANDE": "Potrero Grande", "SAN JAVIER": "San Javier",
    "SAN MANUEL EN PERQUILAUQUEN": "San Manuel en Perquilauquén", "TALCA U.C.": "Talca U.C.",
}
NOTES = {
    "HURTADO": "Telemetry gap 16 Jul-4 Aug: the measured 373 mm total is distributed over the gap days in "
               "proportion to the other Coquimbo stations",
    "CONVENTO VIEJO": "No valid data 28 Jul-3 Aug and 5 Aug (counter did not advance); O'Higgins Region",
    "BULLILEO EMBALSE": "Telemetry recorded 60 % of the archive total in Jan-Apr; values from May onward are "
                        "probably underestimates",
    "ARMERILLO DGA": "Telemetry recorded 85 % of the archive total in Jan-Apr; values from May onward may be "
                     "underestimates",
    "MELOZAL": "18-22 Jun removed as suspect (about 200 mm while neighbouring stations had < 10 mm)",
    "LOS QUEÑES": "Days without a valid observation are missing",
}


def dms(v, sign=-1):
    """DGA packed degrees-minutes-seconds (e.g. 301235 = 30 deg 12' 35") to signed decimal degrees."""
    v = int(v)
    return round(sign * (v // 10000 + (v // 100 % 100) / 60 + (v % 100) / 3600), 5)


def main():
    days, meta = [], []
    for region, label in [("coquimbo", "Coquimbo"), ("maule", "Maule")]:
        d = pd.read_csv(DATA / f"{region}_2026_daily.csv", dtype={"station_code": str})
        d = d[(d.date >= START) & (d.date <= END) & ~d.station_code.isin(EXCLUDE)]
        h = pd.read_csv(DATA / f"{region}_historico.csv", dtype={"CODIGO ESTACION": str},
                        usecols=["CODIGO ESTACION", "LAT", "LONG", "ALTITUD"]).drop_duplicates("CODIGO ESTACION")
        h = h.set_index("CODIGO ESTACION")
        for code, g in d.groupby("station_code", sort=False):
            raw = g.station_name.iloc[0]
            name = NAMES[raw]
            days.append(g.set_index("date")["precip_best_mm"].rename(name))
            src = g.source_best.value_counts()
            meta.append({
                "station": name, "dga_code": code, "region": label,
                "lat": dms(h.LAT[code]), "lon": dms(h.LONG[code]), "altitude_m": h.ALTITUD.get(code),
                "days_from_archive": int(src.get("historical_qc", 0)),
                "days_from_telemetry": int(src.get("telemetry", 0)),
                "days_set_to_0mm": int(src.get("missing_all_dry_zero", 0)),
                "days_missing": int(g.precip_best_mm.isna().sum()),
                "total_mm": round(g.precip_best_mm.sum(), 1),
                "notes": NOTES.get(raw, ""),
            })
    table = pd.concat(days, axis=1)
    table.index.name = "date"
    expected = pd.date_range(START, END).strftime("%Y-%m-%d")
    assert list(table.index) == list(expected), "dates are not a complete daily sequence"
    table.round(2).to_csv(DATA / "precipitation_daily_2026.csv", na_rep="")
    pd.DataFrame(meta).to_csv(DATA / "stations_2026.csv", index=False)
    print(f"{table.shape[0]} days x {table.shape[1]} stations; missing values: {int(table.isna().sum().sum())}")


if __name__ == "__main__":
    main()
