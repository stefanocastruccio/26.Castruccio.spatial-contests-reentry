"""One-request-per-chunk version (the CDS archive queue had 3,511 requests
waiting for 65 slots, so each request costs one long wait). Derived from the yearly-request version of download_precip_history.py.
Same dataset, variable, product, level, time (06 UTC), format, crop and output files as download_precip_history.py;
the only change is the grouping: ONE CDS request for all years of the range that still miss a file (all months, days 1-31; CDS drops invalid dates) instead of one
per month, because the cost is the queue wait per request (Jan 1985: 6.7 h queued, 5 s processing; limit 90,000 fields per
request, a year is 365). The year is split locally into the same monthly files tp_YYYYMM.nc, each checked for the right
number of days. A year is skipped only if all its monthly files exist for all regions; months already present are not
rewritten. Refuses 2020 or later. Credentials from ~/.cdsapirc (never printed). Temporary GRIB under TMPROOT (large).
usage: python3 download_precip_onerequest.py first_year last_year"""
import calendar, os, sys, tempfile, time
import cdsapi, numpy as np, xarray as xr

Y0, Y1 = int(sys.argv[1]), int(sys.argv[2])
if Y1 >= 2020:
    sys.exit("refusing to download 2020 or later: the competition year stays blind")
BOX = dict(lat=(44.0, 47.5), lon=(6.0, 14.0))
REGIONS = dict(carpathians=dict(lat=(44.0, 50.5), lon=(16.5, 28.0)), pyrenees=dict(lat=(40.5, 45.0), lon=(-4.0, 6.0)))
OUT = os.environ["PRECIP_OUT"]
EXTRA = [r for r in os.environ.get("EXTRA_REGIONS", "").split(",") if r]
SKIP_ALPS = os.environ.get("SKIP_ALPS") == "1"          # 2015-2019: the Alpine files already exist elsewhere
DIRS = ({} if SKIP_ALPS else {"alps": OUT}) | {r: f"{OUT}_{r}" for r in EXTRA}
TMPROOT = os.environ.get("TMPROOT", "<GROUP_SPACE>/cerra_tmp")
for d in list(DIRS.values()) + [TMPROOT]: os.makedirs(d, exist_ok=True)
client = cdsapi.Client(quiet=True)


def crop(ds, BOX=BOX):  # identical to download_precip_history.py
    lat, lon = ds["latitude"], ds["longitude"] % 360
    lon = xr.where(lon > 180, lon - 360, lon)
    m = (lat >= BOX["lat"][0]) & (lat <= BOX["lat"][1]) & (lon >= BOX["lon"][0]) & (lon <= BOX["lon"][1])
    rows = np.where(m.any(m.dims[1]))[0]; cols = np.where(m.any(m.dims[0]))[0]
    return ds.isel({m.dims[0]: slice(rows.min(), rows.max() + 1), m.dims[1]: slice(cols.min(), cols.max() + 1)})


need = [y for y in range(Y0, Y1 + 1)
        if not all(os.path.exists(os.path.join(d, f"tp_{y}{mo:02d}.nc")) for d in DIRS.values() for mo in range(1, 13))]
print(Y0, Y1, "years needing a request:", need, flush=True)
if not need: sys.exit(0)
t0 = time.time(); print(time.strftime("%F %T"), "submitting one request for", len(need), "years", flush=True)
with tempfile.TemporaryDirectory(dir=TMPROOT) as tmp:
    target = os.path.join(tmp, f"tp_{need[0]}_{need[-1]}.grib")
    client.retrieve("reanalysis-cerra-land",
                    {"variable": ["total_precipitation"], "level_type": "surface", "product_type": ["analysis"],
                     "year": [str(y) for y in need], "month": [f"{m:02d}" for m in range(1, 13)],
                     "day": [f"{d:02d}" for d in range(1, 32)], "time": ["06:00"], "data_format": "grib"}, target)
    print(time.strftime("%F %T"), f"retrieved {os.path.getsize(target) / 1e9:.2f} GB in {time.time() - t0:.0f}s", flush=True)
    ALL = xr.open_dataset(target, engine="cfgrib"); var = list(ALL.data_vars)[0]
    yrs = ALL["time"].dt.year.values
    for year in need:
        y = str(year)
        files = {(r, mo): os.path.join(d, f"tp_{y}{mo:02d}.nc") for r, d in DIRS.items() for mo in range(1, 13)}
        full = ALL.isel(time=np.flatnonzero(yrs == year))
        if full.sizes["time"] != (366 if calendar.isleap(year) else 365):
            sys.exit(f"{y}: {full.sizes['time']} days in the request")
        months = full["time"].dt.month.values
        for r in DIRS:
            reg = crop(full, BOX if r == "alps" else REGIONS[r])
            for mo in range(1, 13):
                f = files[(r, mo)]
                tp = reg[var].isel(time=np.flatnonzero(months == mo)).astype("float32").load()
                if os.path.exists(f):  # already written by the monthly script: check the yearly split reproduces it
                    old = xr.open_dataset(f)["tp"]
                    same = old.shape == tp.shape and bool((old["time"].values == tp["time"].values).all())
                    print(y, mo, r, "exists; same shape/times", same, "max |diff|",
                          float(np.abs(old.values - tp.values).max()) if same else "n/a", flush=True)
                    continue
                nd = calendar.monthrange(year, mo)[1]
                if tp.sizes["time"] != nd:
                    sys.exit(f"{r} {y}-{mo:02d}: {tp.sizes['time']} days instead of {nd}")
                tp.attrs.update(units="mm", long_name="CERRA-Land total precipitation, 24 h ending 06 UTC")
                tp.to_dataset(name="tp").to_netcdf(f + ".part", encoding={"tp": {"zlib": True, "complevel": 4}})
                os.replace(f + ".part", f)
            print(y, r, var, dict(tp.sizes), "12 months written", f"{time.time() - t0:.0f}s", flush=True)
