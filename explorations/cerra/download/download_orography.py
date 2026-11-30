"""CERRA elevation (orography) for the Alpine box, one static field, same grid and crop as
the 2 m temperature downloader of an earlier stage (not included). Writes data/cerra/orography.nc. Credentials from ~/.cdsapirc (never printed)."""
import os, sys, tempfile
import cdsapi, numpy as np, xarray as xr

R = "<REPO>"
sys.path.insert(0, os.path.join(R, "explorations", "cerra"))
OUT = os.path.join(R, "data", "cerra", "orography.nc")
BOX = dict(lat=(44.0, 47.5), lon=(6.0, 14.0))  # the Alpine box of download_precip_history.py


def crop(ds):  # identical to download_precip_history.py
    lat, lon = ds["latitude"], ds["longitude"] % 360
    lon = xr.where(lon > 180, lon - 360, lon)
    m = (lat >= BOX["lat"][0]) & (lat <= BOX["lat"][1]) & (lon >= BOX["lon"][0]) & (lon <= BOX["lon"][1])
    rows = np.where(m.any(m.dims[1]))[0]; cols = np.where(m.any(m.dims[0]))[0]
    return ds.isel({m.dims[0]: slice(rows.min(), rows.max() + 1), m.dims[1]: slice(cols.min(), cols.max() + 1)})


if os.path.exists(OUT):
    sys.exit("orography already downloaded")
with tempfile.TemporaryDirectory() as tmp:
    target = os.path.join(tmp, "orog.grib")
    cdsapi.Client(quiet=True).retrieve("reanalysis-cerra-single-levels",
        {"variable": ["orography"], "level_type": "surface_or_atmosphere", "data_type": ["reanalysis"],
         "product_type": ["analysis"], "year": ["2015"], "month": ["01"], "day": ["01"], "time": ["00:00"],
         "data_format": "grib"}, target)
    ds = crop(xr.open_dataset(target, engine="cfgrib"))
    name = list(ds.data_vars)[0]
    z = ds[name].squeeze(drop=True).astype("float32").load()
    print("GRIB variable", name, ds[name].attrs.get("units"), dict(z.sizes))
    z.attrs.update(units=ds[name].attrs.get("units", "m"), long_name="CERRA orography (surface elevation)")
    z.to_dataset(name="orography").to_netcdf(OUT + ".part")
    os.replace(OUT + ".part", OUT)
    print("written", OUT, f"min {float(z.min()):.0f} max {float(z.max()):.0f}")
