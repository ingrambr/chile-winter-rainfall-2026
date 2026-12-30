"""Download the ERA5 fields used in 08_synoptic.py from the Copernicus Climate Data Store
(requires a CDS account and ~/.cdsapirc).

Domain 15-50 S, 100-60 W, 0.5 deg, 00/06/12/18 UTC, May-September:
  single levels   vertical integrals of eastward and northward water-vapour flux (IVT), total column
                  water vapour, 0 degC isotherm height, mean sea-level pressure, total precipitation
  pressure levels geopotential at 500 hPa, temperature at 850 hPa
With --extras: const.nc (land-sea mask and surface geopotential) and land_swvl_0701.nc (ERA5-Land soil
water, 0-100 cm, 1 July of every year).

Files are saved as <ERA5_DIR>/<kind>_<year>.nc; files already present are skipped. Examples:
    python scripts/06_era5_download.py --years 1960-2026
    python scripts/06_era5_download.py --extras

Author: Ben Ingram
"""
import os
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# ERA5 directory (about 4 GB); override with the ERA5_DIR environment variable.
OUT = Path(os.environ.get("ERA5_DIR", Path.home() / "Data" / "ERA5" / "CentralChile_1960-2026"))

AREA = [-15, -100, -50, -60]  # N, W, S, E
GRID = [0.5, 0.5]
MONTHS = ["05", "06", "07", "08", "09"]
DAYS = [f"{d:02d}" for d in range(1, 32)]
TIMES = ["00:00", "06:00", "12:00", "18:00"]

REQUESTS = {
    "sfc": ("reanalysis-era5-single-levels", {
        "variable": [
            "vertical_integral_of_eastward_water_vapour_flux",
            "vertical_integral_of_northward_water_vapour_flux",
            "total_column_water_vapour",
            "zero_degree_level",
            "mean_sea_level_pressure",
            "total_precipitation",
        ],
    }),
    "pl": ("reanalysis-era5-pressure-levels", {
        "variable": ["geopotential", "temperature"],
        "pressure_level": ["500", "850"],
    }),
}


EXTRAS = {
    "const.nc": ("reanalysis-era5-single-levels", {
        "product_type": ["reanalysis"], "variable": ["land_sea_mask", "geopotential"],
        "year": ["2026"], "month": ["01"], "day": ["01"], "time": ["00:00"],
        "area": AREA, "grid": GRID, "data_format": "netcdf", "download_format": "unarchived"}),
    "land_swvl_0701.nc": ("reanalysis-era5-land", {
        "variable": ["volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2",
                     "volumetric_soil_water_layer_3"],
        "year": [str(y) for y in range(1960, 2027)], "month": ["07"], "day": ["01"], "time": ["00:00"],
        "area": [-27, -73, -38, -69], "data_format": "netcdf", "download_format": "unarchived"}),
}


def get_extras(dry_run):
    import cdsapi
    client = None if dry_run else cdsapi.Client()
    for name, (dataset, req) in EXTRAS.items():
        target = OUT / name
        if target.exists() and target.stat().st_size > 0:
            print(f"have {name}")
            continue
        if dry_run:
            print(f"would request {dataset} -> {name}")
            continue
        print(f"requesting {name} ...", flush=True)
        part = target.with_suffix(".part")
        client.retrieve(dataset, req, str(part))
        part.rename(target)
        print(f"saved {name}", flush=True)


def years_arg(text):
    out = []
    for part in text:
        if "-" in part:
            a, b = map(int, part.split("-"))
            out += range(a, b + 1)
        else:
            out.append(int(part))
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", nargs="+", help="e.g. 2026 1984 or 1960-2025")
    ap.add_argument("--extras", action="store_true", help="download const.nc and land_swvl_0701.nc")
    ap.add_argument("--kinds", nargs="+", default=list(REQUESTS), choices=list(REQUESTS))
    ap.add_argument("--dry-run", action="store_true", help="list the requests without sending them")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if args.extras:
        get_extras(args.dry_run)
    if not args.years:
        return
    client = None
    for year in years_arg(args.years):
        for kind in args.kinds:
            target = OUT / f"{kind}_{year}.nc"
            if target.exists() and target.stat().st_size > 0:
                print(f"have {target.name}")
                continue
            dataset, req = REQUESTS[kind]
            req = dict(req, product_type=["reanalysis"], year=[str(year)], month=MONTHS, day=DAYS,
                       time=TIMES, area=AREA, grid=GRID, data_format="netcdf", download_format="unarchived")
            if args.dry_run:
                print(f"would request {dataset} -> {target.name}")
                continue
            if client is None:
                import cdsapi
                client = cdsapi.Client()
            print(f"requesting {target.name} ...", flush=True)
            part = target.with_suffix(".part")
            client.retrieve(dataset, req, str(part))
            part.rename(target)
            print(f"saved {target.name}", flush=True)


if __name__ == "__main__":
    main()
