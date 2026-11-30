"""CERRA land-sea mask and orography (static fields) for the follow-up regions
(Carpathians, Pyrenees; boxes as in download_precip_history.py / explorations/cerra/FOLLOWUP_REGIONS.md), plus the Alpine
crop as a check against explorations/cerra/archive_test/grid/. Same request keys as download_orography.py, both variables
in one request. Writes data/cerra/grid_<region>/{land_sea_mask,orography}.nc. Credentials from ~/.cdsapirc (never printed)."""
import os, sys, tempfile, time
import cdsapi, numpy as np, xarray as xr

R = "<REPO>"
BOXES = dict(alps=dict(lat=(44.0, 47.5), lon=(6.0, 14.0)), carpathians=dict(lat=(44.0, 50.5), lon=(16.5, 28.0)),
             pyrenees=dict(lat=(40.5, 45.0), lon=(-4.0, 6.0)))


def crop(ds, BOX):  # identical to download_precip_history.py
    lat, lon = ds["latitude"], ds["longitude"] % 360
    lon = xr.where(lon > 180, lon - 360, lon)
    m = (lat >= BOX["lat"][0]) & (lat <= BOX["lat"][1]) & (lon >= BOX["lon"][0]) & (lon <= BOX["lon"][1])
    rows = np.where(m.any(m.dims[1]))[0]; cols = np.where(m.any(m.dims[0]))[0]
    return ds.isel({m.dims[0]: slice(rows.min(), rows.max() + 1), m.dims[1]: slice(cols.min(), cols.max() + 1)})


t0 = time.time(); print(time.strftime("%F %T"), "submitting", flush=True)
with tempfile.TemporaryDirectory() as tmp:
    target = os.path.join(tmp, "static.grib")
    cdsapi.Client(quiet=True).retrieve("reanalysis-cerra-single-levels",
        {"variable": ["land_sea_mask", "orography"], "level_type": "surface_or_atmosphere", "data_type": ["reanalysis"],
         "product_type": ["analysis"], "year": ["2015"], "month": ["01"], "day": ["01"], "time": ["00:00"],
         "data_format": "grib"}, target)
    print(time.strftime("%F %T"), f"retrieved in {time.time() - t0:.0f}s", flush=True)
    for short, fname in (("lsm", "land_sea_mask"), ("orog", "orography")):
        ds = xr.open_dataset(target, engine="cfgrib", filter_by_keys={"shortName": short})
        for r, B in BOXES.items():
            d = os.path.join(R, "data", "cerra", f"grid_{r}"); os.makedirs(d, exist_ok=True)
            c = crop(ds, B)[[short]].load(); c.to_netcdf(os.path.join(d, fname + ".nc"))
            v = c[short].values; extra = f" land frac (>=0.5) {float((v >= 0.5).mean()):.2f}" if short == "lsm" else f" min {v.min():.0f} max {v.max():.0f}"
            print(r, fname, dict(c[short].sizes), extra, flush=True)
g = os.path.join(R, "explorations", "cerra", "archive_test", "grid")
for f, k in (("land_sea_mask", "lsm"), ("orography", "orog")):
    a = xr.open_dataset(os.path.join(g, f + ".nc"))[k].values; b = xr.open_dataset(os.path.join(R, "data", "cerra", "grid_alps", f + ".nc"))[k].values
    print("check alps", f, "max |diff| vs archive_test/grid:", float(np.abs(a - b).max()), flush=True)
