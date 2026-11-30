"""Fix the 74 x 117 window of each source region from the land-sea mask and orography only (DESIGN.md, step 0).
Rule: among all 74 x 117 windows inside the regional crop, keep those whose land fraction (mask >= 0.5) is at least the
Alps' minus 0.05 (if none, those within 0.05 of the best land fraction available); pick the one whose land-cell
orography is closest to the Alps' land-cell orography in Wasserstein-1 distance. No precipitation is read."""
import json, os, numpy as np, xarray as xr
from scipy.stats import wasserstein_distance

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "cerra")
def grid(r):
    lsm = xr.open_dataset(f"{R}/grid_{r}/land_sea_mask.nc"); oro = xr.open_dataset(f"{R}/grid_{r}/orography.nc")
    return lsm[list(lsm.data_vars)[0]].values.squeeze() >= 0.5, oro[list(oro.data_vars)[0]].values.squeeze().astype(float)
la, za = grid("alps"); assert la.shape == (74, 117); fa = la.mean(); ref = za[la]
out = {"alps": dict(land_frac=float(fa))}
for r in ("carpathians", "pyrenees"):
    l, z = grid(r); ny, nx = l.shape; W = []
    for i in range(ny - 74 + 1):
        for j in range(nx - 117 + 1):
            W.append((i, j, l[i:i + 74, j:j + 117].mean()))
    fr = np.array([w[2] for w in W]); thr = fa - 0.05 if (fr >= fa - 0.05).any() else fr.max() - 0.05
    cand = [w for w in W if w[2] >= thr]
    d = [wasserstein_distance(z[i:i + 74, j:j + 117][l[i:i + 74, j:j + 117]], ref) for i, j, _ in cand]
    i, j, f = cand[int(np.argmin(d))]
    out[r] = dict(row0=int(i), col0=int(j), land_frac=float(f), w1_orography_m=float(min(d)), n_candidates=len(cand),
                  threshold=float(thr), crop_shape=[ny, nx])
    print(r, out[r], flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "windows.json"), "w"), indent=1)
