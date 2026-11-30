"""Part S, methods S1 (archive simple kriging) and S2 (EOF reconstruction) for one archive; choices on the 2018 validation
days exactly as ../sparse_test/archive_methods.py, with the archive replaced. usage: arch_lin.py A3|A12|A28"""
import json, sys, numpy as np, scipy.linalg as sl
from common_scale import load, split_ids, masks, OUT, TASKS, save_obj, alpine_archive

name = sys.argv[1]
D = load(); tr, va, vd, td = split_ids(D); land = D["land"]
X = D["tp"][:, land].astype(np.float64)
Xtr = alpine_archive(D, tr, name)[:, land].astype(np.float64); mu = Xtr.mean(0); Xc = Xtr - mu
C = Xc.T @ Xc / (len(Xtr) - 1); dC = np.diag(C).copy()
U, s, Vt = np.linalg.svd(Xc, full_matrices=False); L = Vt.T * (s / np.sqrt(len(Xtr) - 1))
cells = np.flatnonzero(land.ravel()); print(name, "archive days", len(Xtr), flush=True)


def mk(d, task):
    m = masks(D, d, task).ravel()[cells]; return ~m, m


def sk(d, task, a):
    o, m = mk(d, task); Cs = (1 - a) * C[np.ix_(np.r_[np.flatnonzero(o), np.flatnonzero(m)], np.flatnonzero(o))]
    no = o.sum(); Coo = Cs[:no].copy(); Coo[np.diag_indices(no)] = dC[o]
    w = sl.cho_solve(sl.cho_factor(Coo + 1e-6 * np.eye(no)), X[d, o] - mu[o])
    return np.maximum(mu[m] + Cs[no:] @ w, 0), X[d, m]


def eof(d, task, K, lam):
    o, m = mk(d, task); Lo = L[o, :K]
    c = np.linalg.solve(Lo.T @ Lo + lam * np.eye(K), Lo.T @ (X[d, o] - mu[o]))
    return np.maximum(mu[m] + L[m, :K] @ c, 0), X[d, m]


def mse(f, days, task, *a):
    e = [f(d, task, *a) for d in days]; return float(np.mean(np.concatenate([(p - y) ** 2 for p, y in e])))


choice = {}
for task in TASKS:
    A = {a: mse(sk, vd, task, a) for a in (0.01, 0.03, 0.1, 0.3, 0.6)}; a = min(A, key=A.get)
    E = {(K, l): mse(eof, vd, task, K, l) for K in (5, 10, 20, 50, 100, 200, 400) for l in (0.01, 0.1, 1, 10, 100)}
    K, l = min(E, key=E.get)
    choice[task] = dict(sk_shrink=a, sk_val_rmse=A[a] ** 0.5, eof_K=K, eof_lambda=l, eof_val_rmse=E[(K, l)] ** 0.5)
    print(task, choice[task], flush=True)
json.dump(choice, open(f"{OUT}/archive_choices_{name}.json", "w"), indent=1)
for task in TASKS:
    c = choice[task]
    save_obj(f"{OUT}/pred_skarchive_{name}_{task}.npy", [sk(d, task, c["sk_shrink"])[0] for d in td])
    save_obj(f"{OUT}/pred_eof_{name}_{task}.npy", [eof(d, task, c["eof_K"], c["eof_lambda"])[0] for d in td])
print("done", flush=True)
