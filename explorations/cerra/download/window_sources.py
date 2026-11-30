"""Write the Carpathians and Pyrenees precipitation (1985-2019) cropped to the 74 x 117 windows of
explorations/cerra/scaling_test/windows.json (fixed from land mask and orography only), one file per month, same variable,
attributes and encoding as the downloaded files. usage: window_sources.py DATA_DIR OUT_DIR"""
import glob, json, os, sys, xarray as xr
DATA, OUT = sys.argv[1], sys.argv[2]
W = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "explorations", "cerra", "scaling_test", "windows.json")))
for r in ("carpathians", "pyrenees"):
    w = W[r]; o = os.path.join(OUT, f"precip_window_{r}"); os.makedirs(o, exist_ok=True)
    fs = sorted(glob.glob(f"{DATA}/precip_history_1985_2014_{r}/tp_*.nc") + glob.glob(f"{DATA}/precip_history_{r}/tp_*.nc"), key=os.path.basename)
    assert len(fs) == 420, (r, len(fs))
    for f in fs:
        ds = xr.open_dataset(f); dy, dx = [d for d in ds.tp.dims if d != "time"]
        c = ds.isel({dy: slice(w["row0"], w["row0"] + 74), dx: slice(w["col0"], w["col0"] + 117)})
        c.attrs["window"] = f"rows {w['row0']}-{w['row0'] + 73}, cols {w['col0']}-{w['col0'] + 116} of the regional crop (windows.json)"
        c.to_netcdf(os.path.join(o, os.path.basename(f)), encoding={"tp": {"zlib": True, "complevel": 4}}); ds.close()
    print(r, len(fs), "files", flush=True)
