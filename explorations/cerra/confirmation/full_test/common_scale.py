"""Full scaling / zero-shot test (DESIGN.md; code of ../scaling_test with the full archives). The Alpine evaluation data, days and masks are imported unchanged
from ../sparse_test (so the test-day indices and mask seeds are identical); this module adds the larger Alpine archives
and the source-region archives."""
import glob, json, os, sys
import numpy as np, xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["SPARSE_OUT"] = os.environ.get("SCALE_OUT", os.path.join(HERE, "out"))
sys.path.insert(0, os.path.join(HERE, "..", "sparse_test"))
from common_sparse import load, split_ids, masks, OUT, TASKS, save_obj  # noqa: E402,F401
sys.path.insert(0, os.path.join(HERE, "..", "archive_test"))
from common import pick_days  # noqa: E402

_split_ids = split_ids


def split_ids(D):  # noqa: F811  (../ext_test only: TEST_DAYS=wet2019 replaces the test days; default unchanged)
    tr, va, vd, td = _split_ids(D)
    if os.environ.get("TEST_DAYS") == "wet2021_2025":
        lm = D["tp"][:, D["land"]].mean(1)
        td = np.array([i for i, d in enumerate(D["dates"]) if 2021 <= int(d[:4]) <= 2025 and lm[i] > 2.0])
    return tr, va, vd, td

DATA = os.path.join(HERE, "..", "data", "links")
SPARSE_OUT = os.path.join(HERE, "..", "sparse_test", "out")
ARCHIVES = {"A3": [], "A10": list(range(2010, 2017)), "A30": list(range(1990, 2017))}  # extra years before 2015-2017
WIN = json.load(open(os.path.join(HERE, "windows.json")))


def _read(dirname, years, win=None):
    dirs = dirname if isinstance(dirname, list) else [dirname]
    fs = sorted((f for d in dirs for f in glob.glob(os.path.join(DATA, d, "tp_*.nc")) if int(os.path.basename(f)[3:7]) in years),
                key=os.path.basename)
    assert len(fs) == 12 * len(years), f"{dirname}: {len(fs)} files for {len(years)} years"
    ds = xr.concat([xr.open_dataset(f) for f in fs], "time")
    tp = ds.tp.values.astype(np.float32); lat, lon = ds.latitude.values, ds.longitude.values
    if win is not None:
        s = (slice(win["row0"], win["row0"] + 74), slice(win["col0"], win["col0"] + 117))
        tp, lat, lon = tp[(slice(None),) + s], lat[s], lon[s]
    return tp, np.array([str(t)[:10] for t in ds.time.values]), lat, lon


def alpine_archive(D, tr, name):
    """(days, 74, 117) fields of archive `name`: the extra years followed by the sparse test's 2015-2017 days."""
    ex = ARCHIVES[name]
    if not ex: return D["tp"][tr]
    tp, _, _, _ = _read(["precip_history_1985_2014", "precip_history"], ex)
    return np.concatenate([tp, D["tp"][tr]])


def source(region):
    """Source-region dict like load(): tp, dates, land, z, xkm, ykm (window of ../scaling_test step 0), years 1988-2018."""
    w = WIN[region]; s = (slice(w["row0"], w["row0"] + 74), slice(w["col0"], w["col0"] + 117))
    tp, dates, lat, lon = _read([f"precip_history_1985_2014_{region}", f"precip_history_{region}", f"precip_2020_2025_{region}"], list(range(1990, 2021)), w)
    g = lambda v: (lambda d: d[list(d.data_vars)[0]].values.squeeze())(xr.open_dataset(f"{DATA}/grid_{region}/{v}.nc"))[s]
    land = g("land_sea_mask") >= 0.5; z = g("orography").astype(np.float32)
    lon = np.where(lon > 180, lon - 360, lon); c = np.cos(np.deg2rad(lat.mean()))
    return dict(tp=tp, dates=dates, land=land, z=z, xkm=lon * 111.32 * c, ykm=lat * 110.57)


def source_split(S):
    yrs = np.array([int(d[:4]) for d in S["dates"]])
    return np.flatnonzero(yrs <= 2019), pick_days(S, 2020)
