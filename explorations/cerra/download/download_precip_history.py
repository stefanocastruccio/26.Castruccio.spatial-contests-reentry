"""CERRA-Land daily precipitation history 2015-2019 for the Alpine competition,
the monthly-history counterpart of explorations/cerra/download_cerra_land_precip.py (same dataset, request keys, box
and crop): total_precipitation analysis at 06 UTC = 24 h accumulation ending 06 UTC, one request per month (all days),
one NetCDF per month: data/cerra/precip_history/tp_YYYYMM.nc (mm, float32, dims (time, y, x)). Skips finished months;
refuses 2020 or later. Credentials from ~/.cdsapirc (never printed).
usage: python3 download_precip_history.py [first_year last_year]   (default 2015 2019)"""
import calendar, os, sys, tempfile, time
import cdsapi, numpy as np, xarray as xr

Y0, Y1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (2015, 2019)
if Y1 >= 2020:
    sys.exit("refusing to download 2020 or later: the competition year stays blind")
BOX = dict(lat=(44.0, 47.5), lon=(6.0, 14.0))
OUT = os.environ.get("PRECIP_OUT", "<REPO>/data/cerra/precip_history")
os.makedirs(OUT, exist_ok=True)
# extra crops of the SAME full-domain request (request unchanged) for the zero-shot test:
# generous lat/lon boxes, the exact 74 x 117 window is fixed later from the land mask, before any fitting.
REGIONS = dict(carpathians=dict(lat=(44.0, 50.5), lon=(16.5, 28.0)), pyrenees=dict(lat=(40.5, 45.0), lon=(-4.0, 6.0)))
EXTRA = [r for r in os.environ.get("EXTRA_REGIONS", "").split(",") if r]
DIRS = {"alps": OUT, **{r: f"{OUT}_{r}" for r in EXTRA}}
for d in DIRS.values(): os.makedirs(d, exist_ok=True)
client = cdsapi.Client(quiet=True)


def crop(ds, BOX=BOX):  # identical to download_cerra_land_precip.py (BOX defaults to the Alpine box)
    lat, lon = ds["latitude"], ds["longitude"] % 360
    lon = xr.where(lon > 180, lon - 360, lon)
    m = (lat >= BOX["lat"][0]) & (lat <= BOX["lat"][1]) & (lon >= BOX["lon"][0]) & (lon <= BOX["lon"][1])
    rows = np.where(m.any(m.dims[1]))[0]; cols = np.where(m.any(m.dims[0]))[0]
    return ds.isel({m.dims[0]: slice(rows.min(), rows.max() + 1), m.dims[1]: slice(cols.min(), cols.max() + 1)})


for year in range(Y0, Y1 + 1):
    for month in range(1, 13):
        y, mo = str(year), f"{month:02d}"
        fs = {r: os.path.join(d, f"tp_{y}{mo}.nc") for r, d in DIRS.items()}
        if all(os.path.exists(f) for f in fs.values()):
            print(y, mo, "already downloaded", flush=True); continue
        days = [f"{d:02d}" for d in range(1, calendar.monthrange(year, month)[1] + 1)]
        t0 = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, f"tp_{y}{mo}.grib")
            client.retrieve("reanalysis-cerra-land",
                            {"variable": ["total_precipitation"], "level_type": "surface", "product_type": ["analysis"],
                             "year": [y], "month": [mo], "day": days, "time": ["06:00"], "data_format": "grib"}, target)
            full = xr.open_dataset(target, engine="cfgrib"); var = list(full.data_vars)[0]
            for r, f in fs.items():
                if os.path.exists(f): continue
                tp = crop(full, BOX if r == "alps" else REGIONS[r])[var].astype("float32").load()
                if tp.sizes["time"] != len(days):
                    sys.exit(f"{r} {y}-{mo}: {tp.sizes['time']} days instead of {len(days)}")
                tp.attrs.update(units="mm", long_name="CERRA-Land total precipitation, 24 h ending 06 UTC")
                tp.to_dataset(name="tp").to_netcdf(f + ".part", encoding={"tp": {"zlib": True, "complevel": 4}})
                os.replace(f + ".part", f)
                print(y, mo, r, var, dict(tp.sizes), f"min {float(tp.min()):.2f} max {float(tp.max()):.1f}", f"{time.time() - t0:.0f}s", flush=True)
