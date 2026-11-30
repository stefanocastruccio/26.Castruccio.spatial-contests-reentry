"""Archive quantities shared by Addendum A methods 6-8: mean, sd, EOF loadings (2015-2017) and archive simple kriging
(shrinkage a) with leave-one-out predictions at the observed cells."""
import numpy as np, scipy.linalg as sl


class Archive:
    def __init__(self, D, tr):
        self.land = D["land"]; X = D["tp"][:, self.land].astype(np.float64)
        Xtr = X[tr]; self.mu = Xtr.mean(0); Xc = Xtr - self.mu
        self.C = Xc.T @ Xc / (len(tr) - 1); self.dC = np.diag(self.C).copy(); self.sd = np.sqrt(self.dC)
        _, s, Vt = np.linalg.svd(Xc, full_matrices=False); self.L = Vt.T * (s / np.sqrt(len(tr) - 1))

    def sk(self, y_obs, o, m, a):
        """o, m: index arrays (observed, target) of land cells. Returns (pred at m, leave-one-out pred at o), clipped at 0."""
        A = (1 - a) * self.C[np.ix_(o, o)]; A[np.diag_indices(len(o))] = self.dC[o]; A += 1e-6 * np.eye(len(o))
        r = y_obs - self.mu[o]; Ai = sl.cho_solve(sl.cho_factor(A), np.eye(len(o))); al = Ai @ r
        pm = self.mu[m] + (1 - a) * self.C[np.ix_(m, o)] @ al
        loo = y_obs - al / np.diag(Ai)
        return np.maximum(pm, 0), np.maximum(loo, 0)
