"""Poisson fixed-effects model with WONDER-suppressed counts: EM, imputation, robust variance.

Model: Y_cm ~ Poisson(mu_cm), log mu = log pop + county + state x calendar month + year + beta' smoke terms.
Hidden counts: each suppressed month is 1..9; within a county-year their sum is restricted to [lo, hi]
(exact when the annual total is shown). Given mu, the hidden months are independent truncated Poissons
conditioned on that sum, so E[Y | data] and exact draws come from convolutions (dynamic programming)
over at most 12 months x 0..108 deaths.
"""
import numpy as np
from scipy.special import gammaln

YMAX = 9
SMAX = 12 * YMAX + 1


class Groups:
    """Index structure: hidden cells arranged as [G county-years, 12 slots]."""

    def __init__(self, gid_of_row, hidden, lo, hi):
        # gid_of_row: county-year index (0..G-1) for each panel row; hidden: bool per row; lo/hi per group
        self.G = len(lo); self.lo = np.asarray(lo, int); self.hi = np.asarray(hi, int)
        rows = np.where(hidden)[0]; g = gid_of_row[rows]
        order = np.lexsort((rows, g)); rows = rows[order]; g = g[order]
        slot = np.zeros(len(rows), int)
        if len(rows):
            first = np.r_[0, np.where(np.diff(g) != 0)[0] + 1]
            starts = np.repeat(first, np.diff(np.r_[first, len(g)]))
            slot = np.arange(len(rows)) - starts
        self.rows, self.g, self.slot = rows, g, slot
        self.active = np.zeros((self.G, 12), bool); self.active[g, slot] = True


def _pmfs(G: Groups, mu):
    """[G,12,10] pmf over y=0..9: truncated Poisson on 1..9 for hidden slots, point mass at 0 otherwise."""
    P = np.zeros((G.G, 12, YMAX + 1)); P[:, :, 0] = 1.0
    if len(G.rows):
        y = np.arange(1, YMAX + 1)
        m = mu[G.rows][:, None]
        lp = y * np.log(m) - m - gammaln(y + 1)
        lp -= lp.max(1, keepdims=True); p = np.exp(lp); p /= p.sum(1, keepdims=True)
        P[G.g, G.slot, 0] = 0.0; P[G.g, G.slot, 1:] = p
    return P


def _conv(a, b):
    n = SMAX
    return np.fft.irfft(np.fft.rfft(a, 256) * np.fft.rfft(b, 256), 256)[..., :n].clip(min=0)


def _prefix_suffix(P):
    Gn = P.shape[0]
    pre = np.zeros((Gn, 13, SMAX)); suf = np.zeros((Gn, 13, SMAX))
    pre[:, 0, 0] = 1.0; suf[:, 12, 0] = 1.0
    pad = np.zeros((Gn, 12, SMAX)); pad[:, :, :YMAX + 1] = P
    for j in range(12):
        pre[:, j + 1] = _conv(pre[:, j], pad[:, j])
    for j in range(11, -1, -1):
        suf[:, j] = _conv(suf[:, j + 1], pad[:, j])
    return pre, suf


def e_step(G: Groups, mu):
    """Returns E[Y] for hidden rows (aligned with G.rows) and the log normalising constants (for the likelihood)."""
    if not len(G.rows):
        return np.zeros(0), 0.0
    P = _pmfs(G, mu); pre, suf = _prefix_suffix(P)
    loo = _conv(pre[:, :12], suf[:, 1:])                        # [G,12,S]: sum over all other slots
    C = np.concatenate([np.zeros((G.G, 12, 1)), np.cumsum(loo, -1)], -1)   # C[s+1] = sum_{t<=s}
    y = np.arange(YMAX + 1)
    hi = np.clip(G.hi[:, None, None] - y[None, None], -1, SMAX - 1)
    lo = np.clip(G.lo[:, None, None] - y[None, None] - 1, -1, SMAX - 1)
    win = np.take_along_axis(C, hi + 1, -1) - np.take_along_axis(C, lo + 1, -1)   # [G,12,10]
    joint = P * win
    Z = joint.sum(-1)
    EY = (joint * y).sum(-1) / np.maximum(Z, 1e-300)
    return EY[G.g, G.slot], Z


def draw(G: Groups, mu, rng):
    """Exact draw of the hidden counts given mu and the sum restrictions (sequential sampling)."""
    if not len(G.rows):
        return np.zeros(0)
    P = _pmfs(G, mu); _, suf = _prefix_suffix(P)
    Csuf = np.concatenate([np.zeros((G.G, 13, 1)), np.cumsum(suf, -1)], -1)
    lo = G.lo.copy(); hi = G.hi.copy(); out = np.zeros((G.G, 12)); y = np.arange(YMAX + 1)
    for j in range(12):
        h = np.clip(hi[:, None] - y[None], -1, SMAX - 1); l = np.clip(lo[:, None] - y[None] - 1, -1, SMAX - 1)
        w = P[:, j] * (np.take_along_axis(Csuf[:, j + 1], h + 1, -1) - np.take_along_axis(Csuf[:, j + 1], l + 1, -1))
        w = np.maximum(w, 0); w /= np.maximum(w.sum(1, keepdims=True), 1e-300)
        u = rng.random(G.G)[:, None]
        yj = np.minimum((np.cumsum(w, 1) < u).sum(1), YMAX)
        out[:, j] = yj; lo -= yj; hi -= yj
    return out[G.g, G.slot]


def poisson_fit(X, y, off, w=None, beta=None, iters=50, tol=1e-9):
    """Poisson IRLS (y may be non-integer: expected counts). w: row weights (0 drops a row)."""
    n, p = X.shape
    w = np.ones(n) if w is None else w
    if beta is None:
        beta = np.zeros(p); beta[0] = np.log(max((w * y).sum(), 1) / (w * np.exp(off)).sum())
    for _ in range(iters):
        eta = X @ beta + off; mu = np.exp(eta)
        z = eta - off + (y - mu) / mu
        WX = X * (w * mu)[:, None]
        new = np.linalg.solve(X.T @ WX + 1e-10 * np.eye(p), WX.T @ z)
        if np.max(np.abs(new - beta)) < tol:
            beta = new; break
        beta = new
    return beta


def robust_vcov(X, y, off, beta, cluster, w=None):
    """Cluster-robust (by county) sandwich variance for the Poisson fit."""
    w = np.ones(len(y)) if w is None else w
    mu = np.exp(X @ beta + off)
    Binv = np.linalg.inv(X.T @ (X * (w * mu)[:, None]))
    U = X * (w * (y - mu))[:, None]
    cs = np.zeros((cluster.max() + 1, X.shape[1])); np.add.at(cs, cluster, U)
    M = cs.T @ cs
    k = cluster.max() + 1
    return Binv @ M @ Binv * k / (k - 1)


def em_fit(X, yobs, off, hidden, G: Groups, beta=None, iters=500, tol=1e-7):
    """EM for beta with hidden counts. yobs: observed counts (any value in hidden rows is ignored)."""
    y = yobs.astype(float).copy()
    y[hidden] = 3.0
    beta = poisson_fit(X, y, off) if beta is None else beta
    for it in range(iters):
        mu = np.exp(X @ beta + off)
        ey, _ = e_step(G, mu); y[G.rows] = ey
        new = poisson_fit(X, y, off, beta=beta, iters=3)
        if np.max(np.abs(new - beta)) < tol:
            beta = new; break
        beta = new
    return beta, y, it + 1


def rubin(ests, vars_):
    ests = np.asarray(ests); M = len(ests)
    qbar = ests.mean(0); W = np.mean(vars_, 0); B = ests.var(0, ddof=1) if M > 1 else 0 * qbar
    T = W + (1 + 1 / M) * B
    r = (1 + 1 / M) * B / np.maximum(W, 1e-300)
    df = (M - 1) * (1 + 1 / np.maximum(r, 1e-12)) ** 2
    fmi = (r + 2 / (df + 3)) / (r + 1)
    return qbar, T, fmi


def model_vcov(X, y, off, beta, w=None):
    """Inverse Fisher information scaled by the Pearson overdispersion (positive definite; for parameter draws)."""
    w = np.ones(len(y)) if w is None else w
    mu = np.exp(X @ beta + off)
    phi = max((w * (y - mu) ** 2 / mu).sum() / (w.sum() - X.shape[1]), 1.0)
    return phi * np.linalg.inv(X.T @ (X * (w * mu)[:, None]))
