"""Shared data for the archive test (see DESIGN.md): fields, land cells, test/validation days, masks."""
import glob, os
import numpy as np, xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
# daily precipitation files tp_YYYYMM.nc (2015-2019); on the CRC: data/cerra/precip_history of the crc-results branch
PRECIP = os.environ.get("PRECIP_DIR", os.path.join(HERE, "..", "data", "links", "alps_2017_2025"))
GRID = os.path.join(HERE, "grid")  # CERRA land-sea mask and orography, same 74 x 117 crop
OUT = os.environ.get("OUT_DIR", os.path.join(HERE, "out")); os.makedirs(OUT, exist_ok=True)


def load():
    fs = sorted(glob.glob(os.path.join(PRECIP, "tp_*.nc")))
    ds = xr.concat([xr.open_dataset(f) for f in fs], "time")
    assert len(fs) == 108, f"expected 108 monthly files in {PRECIP}, found {len(fs)}"
    tp = ds.tp.values.astype(np.float32)                                  # (days, 74, 117)
    dates = np.array([str(t)[:10] for t in ds.time.values])
    lsm = xr.open_dataset(os.path.join(GRID, "land_sea_mask.nc")).lsm.values >= 0.5
    z = xr.open_dataset(os.path.join(GRID, "orography.nc")).orog.values.astype(np.float32)
    lat = ds.latitude.values; lon = ds.longitude.values; lon = np.where(lon > 180, lon - 360, lon)
    # approximate km coordinates (local equirectangular projection at 45.75 N)
    xkm = lon * 111.32 * np.cos(np.deg2rad(45.75)); ykm = lat * 110.57
    return dict(tp=tp, dates=dates, land=lsm, z=z, xkm=xkm, ykm=ykm)


def pick_days(D, year):
    """First two days of each month of `year` with land-mean precipitation > 2 mm."""
    land = D["land"]; out = []
    for m in range(1, 13):
        idx = [i for i, d in enumerate(D["dates"]) if d.startswith(f"{year}-{m:02d}")]
        wet = [i for i in idx if D["tp"][i][land].mean() > 2.0]
        out += wet[:2]
    return np.array(out)


def masks(D, day_idx, task):
    """Boolean (74, 117) mask of withheld land cells for one day and task; seed fixed per day and task."""
    land = D["land"]; ny, nx = land.shape
    rng = np.random.default_rng(1000 * int(day_idx) + (1 if task == "blocks" else 2))
    m = np.zeros_like(land)
    if task == "random":
        cells = np.flatnonzero(land); k = int(round(0.10 * len(cells)))
        m.flat[rng.choice(cells, k, replace=False)] = True
        return m
    tiles = [(i, j) for i in range(0, ny, 8) for j in range(0, nx, 8)]
    for t in rng.permutation(len(tiles)):
        i, j = tiles[t]; m[i:i + 8, j:j + 8] = True; m &= land
        if m.sum() >= 0.20 * land.sum():
            break
    return m


def split_ids(D):
    yrs = np.array([int(d[:4]) for d in D["dates"]])
    return np.flatnonzero(yrs <= 2019), np.flatnonzero(yrs == 2020), pick_days(D, 2020), pick_days(D, 2021)
