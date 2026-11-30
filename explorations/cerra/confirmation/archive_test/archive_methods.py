"""Methods 2 (simple kriging with the archive covariance) and 3 (EOF reconstruction); choices on the 2018 validation days."""
import json, numpy as np, scipy.linalg as sl
from common import load, split_ids, masks, OUT

D = load(); tr, va, vd, td = split_ids(D); land = D["land"]
X = D["tp"][:, land].astype(np.float64)                                    # (days, 7670)
Xtr = X[tr]; mu = Xtr.mean(0); Xc = Xtr - mu
C = Xc.T @ Xc / (len(tr) - 1); dC = np.diag(C).copy()
U, s, Vt = np.linalg.svd(Xc, full_matrices=False); L = Vt.T * (s / np.sqrt(len(tr) - 1))   # loadings, unit-variance scores
cells = np.flatnonzero(land.ravel())


def mk(d, task):
    m = masks(D, d, task).ravel()[cells]; return ~m, m


def sk(d, task, a):
    o, m = mk(d, task); Cs = (1 - a) * C; Cs[np.diag_indices_from(Cs)] = dC
    w = sl.cho_solve(sl.cho_factor(Cs[np.ix_(o, o)] + 1e-6 * np.eye(o.sum())), X[d, o] - mu[o])
    return np.maximum(mu[m] + Cs[np.ix_(m, o)] @ w, 0), X[d, m]


def eof(d, task, K, lam):
    o, m = mk(d, task); Lo = L[o, :K]
    c = np.linalg.solve(Lo.T @ Lo + lam * np.eye(K), Lo.T @ (X[d, o] - mu[o]))
    return np.maximum(mu[m] + L[m, :K] @ c, 0), X[d, m]


def mse(f, days, task, *a):
    e = [f(d, task, *a) for d in days]; return float(np.mean(np.concatenate([(p - y) ** 2 for p, y in e])))


choice = {}
for task in ("blocks", "random"):
    A = {a: mse(sk, vd, task, a) for a in (0.01, 0.03, 0.1, 0.3)}
    a = min(A, key=A.get)
    E = {(K, l): mse(eof, vd, task, K, l) for K in (5, 10, 20, 50, 100, 200, 400) for l in (0.01, 0.1, 1, 10, 100)}
    K, l = min(E, key=E.get)
    choice[task] = dict(sk_shrink=a, sk_val_rmse=A[a] ** 0.5, eof_K=K, eof_lambda=l, eof_val_rmse=E[(K, l)] ** 0.5)
    print(task, choice[task], flush=True)
json.dump(choice, open(f"{OUT}/archive_choices.json", "w"), indent=1)
for task in ("blocks", "random"):
    c = choice[task]
    P = [sk(d, task, c["sk_shrink"]) for d in td]; E_ = [eof(d, task, c["eof_K"], c["eof_lambda"]) for d in td]
    np.save(f"{OUT}/pred_skarchive_{task}.npy", np.array([p for p, _ in P], dtype=object), allow_pickle=True)
    np.save(f"{OUT}/pred_eof_{task}.npy", np.array([p for p, _ in E_], dtype=object), allow_pickle=True)
    np.save(f"{OUT}/truth_{task}.npy", np.array([y for _, y in P], dtype=object), allow_pickle=True)
print("done", flush=True)
