"""Log-opinion-pool ensemble with non-negative weights learned on out-of-sample predictions, plus calibration."""
import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6
logit = lambda p: np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
expit = lambda x: 1 / (1 + np.exp(-x))


class Pool:
    """p_k proportional to exp(b_k + sum_m w_m log p_mk), w >= 0. Correlated models share weight through a ridge
    penalty toward zero instead of each adding confidence."""

    def __init__(self, names, l2=2e-3):
        self.names, self.l2 = list(names), l2

    def fit(self, P, y):
        L = np.log(np.clip(np.stack([P[n] for n in self.names], 1), EPS, 1))
        n, M, K = L.shape
        Y = np.eye(K)[y]

        def f(t):
            w, b = t[:M], np.concatenate([t[M:], [0.]])
            z = np.einsum("nmk,m->nk", L, w) + b
            z -= z.max(1, keepdims=True)
            q = np.exp(z); q /= q.sum(1, keepdims=True)
            r = q - Y
            loss = -np.log(np.clip((q * Y).sum(1), EPS, 1)).mean() + self.l2 * (w ** 2).sum()
            return loss, np.concatenate([np.einsum("nmk,nk->m", L, r) / n + 2 * self.l2 * w, r.mean(0)[:-1]])
        s = minimize(f, np.concatenate([np.full(M, 1 / M), np.zeros(K - 1)]), jac=True, method="L-BFGS-B",
                     bounds=[(0, None)] * M + [(-1, 1)] * (K - 1))
        self.w, self.b = s.x[:M], np.concatenate([s.x[M:], [0.]])
        return self

    def predict(self, P):
        L = np.log(np.clip(np.stack([P[n] for n in self.names], 1), EPS, 1))
        z = np.einsum("nmk,m->nk", L, self.w) + self.b
        q = np.exp(z - z.max(1, keepdims=True))
        return q / q.sum(1, keepdims=True)


class Calibrator:
    def __init__(self, method):
        self.method = method

    def fit(self, p, y):
        p, y = np.asarray(p, float), np.asarray(y, int)
        if self.method == "platt":
            self.m = LogisticRegression(C=1e3).fit(logit(p)[:, None], y)
        elif self.method == "isotonic":
            self.m = IsotonicRegression(y_min=.01, y_max=.99, out_of_bounds="clip").fit(p, y)
        return self

    def predict(self, p):
        p = np.asarray(p, float)
        if self.method == "platt":
            return self.m.predict_proba(logit(p)[:, None])[:, 1]
        return self.m.predict(p) if self.method == "isotonic" else p


def logloss(P, y):
    P = np.asarray(P)
    p = P[np.arange(len(y)), y] if P.ndim == 2 else np.where(y == 1, P, 1 - P)
    return float(-np.log(np.clip(p, EPS, 1)).mean())


def brier(P, y):
    P = np.asarray(P)
    return float(((P - np.eye(P.shape[1])[y]) ** 2).sum(1).mean()) if P.ndim == 2 else float(((P - y) ** 2).mean())


def reliability(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    out = []
    for ix in np.array_split(np.argsort(p, kind="stable"), min(bins, max(len(p) // 30, 1))):
        out.append(dict(p=float(p[ix].mean()), y=float(y[ix].mean()), n=len(ix)))
    return out


def ece(p, y, bins=10):
    r = reliability(p, y, bins)
    return float(sum(b["n"] * abs(b["p"] - b["y"]) for b in r) / sum(b["n"] for b in r))
