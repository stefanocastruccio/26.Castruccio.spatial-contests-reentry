"""(post hoc): CRPS of a predictive distribution given by its quantiles q_k at levels
tau_k = (k - 0.5)/m (not a sample): quantile-score approximation CRPS ~ (2/m) sum_k QS_tau_k(q_k, y),
QS_tau(q, y) = (1{y < q} - tau)(q - y). Samples (diffusion_*, cgsk_*) keep the fair ensemble estimator."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sparse_test"))
from probscore_lib import crps as crps_fair


def crps_qs(X, y):
    """X (n, m) quantiles at (k - 0.5)/m (sorted here), y (n,): per-cell CRPS (quantile-score approximation)."""
    X = np.sort(np.asarray(X, float), 1); m = X.shape[1]; tau = (np.arange(1, m + 1) - 0.5) / m
    return 2.0 / m * (((y[:, None] < X) - tau[None]) * (X - y[:, None])).sum(1)


def is_quantile_method(name):
    return not name.startswith(("diffusion_", "cgsk_"))


def is_gaussian_method(name):  # Gaussian / log-Gaussian predictive distributions censored at zero
    return name == "rk" or name.startswith(("rkb_", "skarchive_", "logsk_"))


def crps_for(name, X, y, qs, exact=False):
    if exact and is_gaussian_method(name): return crps_exact(name, X, y)[0]
    return crps_qs(X, y) if qs and is_quantile_method(name) else crps_fair(X, y)


# (post hoc check): exact CRPS of the Gaussian-based predictive distributions, from the stored quantile members.
# rk_*, skarchive_*: X = max(W, 0), W ~ N(mu, s^2) (censored at zero), closed form. logsk_*: X = expm1(max(W, 0)),
# W ~ N(m, s^2) on the log1p scale, CRPS in mm by Gauss-Legendre quadrature over u = log1p(x). (mu, s) are recovered exactly
# from the two largest members (members_k = max(mu + s z_k, 0), z_k = Phi^-1((k - 0.5)/32)); cells with fewer than two
# positive members do not identify (mu, s) and keep the quantile-score value (fraction reported by the caller).
from scipy.stats import norm as _norm
_ZQ = _norm.ppf((np.arange(1, 33) - 0.5) / 32)
_GX, _GW = np.polynomial.legendre.leggauss(96)


def _H(t):  # antiderivative of Phi(t)^2
    return t * _norm.cdf(t) ** 2 + 2 * _norm.pdf(t) * _norm.cdf(t) - _norm.cdf(np.sqrt(2) * t) / np.sqrt(np.pi)


def recover(X):
    """X (n, 32) sorted, = max(mu + s z, 0) on the working scale. Returns mu, s, ok (identified), max reconstruction error."""
    s = (X[:, -1] - X[:, -2]) / (_ZQ[-1] - _ZQ[-2]); mu = X[:, -1] - s * _ZQ[-1]; ok = X[:, -2] > 0
    err = np.abs(np.maximum(mu[:, None] + s[:, None] * _ZQ[None], 0) - X)[ok].max() if ok.any() else 0.0
    return mu, s, ok, float(err)


def crps_cnorm0(mu, s, y):
    """CRPS of max(W, 0), W ~ N(mu, s^2), at y >= 0: s [H(z) - H(l) + H(-z)], z = (y - mu)/s, l = -mu/s."""
    s = np.maximum(s, 1e-12); z = (y - mu) / s; l = -mu / s
    return s * (_H(z) - _H(l) + _H(-z))


def _gl(a, b, f):
    h = (b - a) / 2; u = a[:, None] + h[:, None] * (_GX[None] + 1); return h * (f(u) * _GW[None]).sum(1)


def crps_logcnorm0(m, s, y):
    """CRPS (mm) of expm1(max(W, 0)), W ~ N(m, s^2), at y >= 0: int_0^inf (F(u) - 1{u >= log1p y})^2 e^u du."""
    s = np.maximum(s, 1e-12); uy = np.log1p(y); U = np.maximum(uy, m + 9 * s) + 0.5; z0 = np.zeros_like(uy)
    F = lambda u: _norm.cdf((u - m[:, None]) / s[:, None])
    return _gl(z0, uy, lambda u: F(u) ** 2 * np.exp(u)) + _gl(uy, U, lambda u: (1 - F(u)) ** 2 * np.exp(u))


def crps_exact(name, X, y):
    """Exact CRPS per cell for rk/rkb/skarchive (censored normal) and logsk (log-censored normal); returns (crps, ok)."""
    X = np.sort(np.asarray(X, float), 1); q = crps_qs(X, y)
    if name.startswith("logsk_"):
        mu, s, ok, _ = recover(np.log1p(X)); c = q.copy(); c[ok] = crps_logcnorm0(mu[ok], s[ok], y[ok])
    else:
        mu, s, ok, _ = recover(X); c = q.copy(); c[ok] = crps_cnorm0(mu[ok], s[ok], y[ok])
    return c, ok
