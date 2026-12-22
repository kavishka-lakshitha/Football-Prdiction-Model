"""Models 01 (Poisson), 02 (Dixon-Coles) and 04 (Bayesian hierarchical).

One penalised Poisson GLM per country, divisions pooled so promoted teams keep their history:
    log lambda_home = mu_div + home_div + att[h] - def[a];  log lambda_away = mu_div + att[a] - def[h]
01: equal weights, light ridge.  02: exponential time decay + low-score correction rho.
04: Gaussian hierarchical priors with variances learned by EM on a Laplace approximation; the posterior
    covariance gives parameter uncertainty that is integrated into the predictive distribution.
"""
from dataclasses import dataclass
import numpy as np
from numba import njit
from scipy.stats import poisson

MAXG = 11


@njit(cache=True)
def _grad_hess(b, h, a, d, hg, ag, w, nd, nt, prec):
    p = 2 * nd + 2 * nt
    g = -prec * b
    H = np.zeros((p, p))
    for i in range(p):
        H[i, i] = prec[i]
    idx = np.zeros(4, np.int64)
    sg = np.zeros(4)
    for m in range(len(h)):
        for side in range(2):
            idx[0] = d[m]; sg[0] = 1.0
            if side == 0:
                idx[1] = 2 * nd + h[m]; idx[2] = 2 * nd + nt + a[m]; y = hg[m]; k = 4
            else:
                idx[1] = 2 * nd + a[m]; idx[2] = 2 * nd + nt + h[m]; y = ag[m]; k = 3
            sg[1] = 1.0; sg[2] = -1.0; idx[3] = nd + d[m]; sg[3] = 1.0
            eta = 0.0
            for i in range(k):
                eta += sg[i] * b[idx[i]]
            lam = np.exp(min(eta, 3.0))
            r = w[m] * (y - lam)
            for i in range(k):
                g[idx[i]] += sg[i] * r
                for j in range(k):
                    H[idx[i], idx[j]] += w[m] * lam * sg[i] * sg[j]
    return g, H


def _rho(lh, la, hg, ag, w):
    m00, m10, m01, m11 = [(hg == i) & (ag == j) for i, j in ((0, 0), (1, 0), (0, 1), (1, 1))]
    best, br = -np.inf, 0.0
    for r in np.linspace(-0.2, 0.1, 31):
        t = np.ones(len(lh))
        t[m00] = 1 - lh[m00] * la[m00] * r; t[m10] = 1 + la[m10] * r
        t[m01] = 1 + lh[m01] * r; t[m11] = 1 - r
        ll = (w * np.log(np.clip(t, 1e-6, None))).sum()
        if ll > best:
            best, br = ll, r
    return float(br)


@dataclass
class GoalFit:
    kind: str
    teams: dict
    divs: dict
    beta: np.ndarray
    n: np.ndarray
    rho: float = 0.0
    cov: np.ndarray | None = None

    def predict(self, div, home, away):
        """(lambda_h, lambda_a, sd_log_h, sd_log_a, min matches seen) - unseen teams sit at the prior mean."""
        nd, nt = len(self.divs), len(self.teams)
        if div not in self.divs:
            return (np.nan, np.nan, np.nan, np.nan, 0)
        i, j, k = self.teams.get(home, -1), self.teams.get(away, -1), self.divs[div]
        b, o = self.beta, 2 * nd
        A = lambda t: b[o + t] if t >= 0 else 0.0
        D = lambda t: b[o + nt + t] if t >= 0 else 0.0
        lh = np.exp(b[k] + b[nd + k] + A(i) - D(j))
        la = np.exp(b[k] + A(j) - D(i))
        sh = sa = 0.0
        if self.cov is not None:
            def sd(ix, sg, miss):
                ix, sg = np.array(ix), np.array(sg)
                return np.sqrt(max(sg @ self.cov[np.ix_(ix, ix)] @ sg, 0) + 0.06 * miss)
            hx = [(k, 1.), (nd + k, 1.)] + ([(o + i, 1.)] if i >= 0 else []) + ([(o + nt + j, -1.)] if j >= 0 else [])
            ax = [(k, 1.)] + ([(o + j, 1.)] if j >= 0 else []) + ([(o + nt + i, -1.)] if i >= 0 else [])
            miss = (i < 0) + (j < 0)
            sh, sa = sd(*zip(*hx), miss), sd(*zip(*ax), miss)
        return (lh, la, sh, sa, int(min(self.n[i] if i >= 0 else 0, self.n[j] if j >= 0 else 0)))


def fit_goals(df, asof, kind, half_life=390., ridge=4., window=1100):
    """df: matches of one country. Only rows strictly before `asof` are used."""
    age = (np.datetime64(asof) - df["date"].values).astype("timedelta64[D]").astype(float)
    m = (age > 0) & (age <= (730 if kind == "poisson" else window))
    if m.sum() < 80:
        return None
    s = {c: df[c].values[m] for c in ("home", "away", "div", "hg", "ag")}
    teams = {t: i for i, t in enumerate(np.unique(np.concatenate([s["home"], s["away"]]).astype(str)))}
    divs = {t: i for i, t in enumerate(np.unique(s["div"].astype(str)))}
    h = np.array([teams[t] for t in s["home"]]); a = np.array([teams[t] for t in s["away"]])
    d = np.array([divs[t] for t in s["div"]])
    hg, ag = s["hg"].astype(float), s["ag"].astype(float)
    w = np.ones(len(h)) if kind == "poisson" else 0.5 ** (age[m] / half_life)
    nd, nt = len(divs), len(teams)
    prec = np.concatenate([np.full(nd, .5), np.full(nd, 2.), np.full(2 * nt, 1.5 if kind == "poisson" else ridge)])
    b = np.zeros(2 * nd + 2 * nt); b[:nd] = .2; b[nd:2 * nd] = .2
    cov = None
    for _ in range(4 if kind == "bayes" else 1):
        for _ in range(12):
            g, H = _grad_hess(b, h, a, d, hg, ag, w, nd, nt, prec)
            step = np.linalg.solve(H, g)
            b = b + np.clip(step, -1, 1)
            if np.abs(step).max() < 1e-5:
                break
        if kind == "bayes":
            cov = np.linalg.inv(H)
            v = np.diag(cov)
            for off in (2 * nd, 2 * nd + nt):
                sl = slice(off, off + nt)
                prec[sl] = 1 / np.clip(np.mean(b[sl] ** 2 + v[sl]), .003, .5)
    n = np.bincount(h, minlength=nt) + np.bincount(a, minlength=nt)
    fit = GoalFit(kind, teams, divs, b, n, cov=cov)
    if kind != "poisson":
        o = 2 * nd
        lh = np.exp(b[d] + b[nd + d] + b[o + h] - b[o + nt + a]); la = np.exp(b[d] + b[o + a] - b[o + nt + h])
        fit.rho = _rho(lh, la, hg, ag, w)
    return fit


def score_matrix(lh, la, rho=0.0, sh=None, sa=None):
    """(N, 11, 11) scoreline probabilities; sh/sa integrate log-rate uncertainty by Gauss-Hermite quadrature."""
    lh, la = np.atleast_1d(np.asarray(lh, float)), np.atleast_1d(np.asarray(la, float))
    rho = np.broadcast_to(np.asarray(rho, float), lh.shape)
    k = np.arange(MAXG)

    def pm(l, s):
        if s is None:
            return poisson.pmf(k, l[:, None])
        x, wt = np.polynomial.hermite_e.hermegauss(5)
        s = np.broadcast_to(np.asarray(s, float), l.shape)
        return sum(wi / wt.sum() * poisson.pmf(k, (l * np.exp(s * xi - s * s / 2))[:, None]) for xi, wi in zip(x, wt))
    M = pm(lh, sh)[:, :, None] * pm(la, sa)[:, None, :]
    M[:, 0, 0] *= 1 - lh * la * rho; M[:, 1, 0] *= 1 + la * rho
    M[:, 0, 1] *= 1 + lh * rho; M[:, 1, 1] *= 1 - rho
    M = np.clip(M, 0, None)
    return M / M.sum(axis=(1, 2), keepdims=True)


_I, _J = np.meshgrid(np.arange(MAXG), np.arange(MAXG), indexing="ij")


def m_1x2(M):
    return np.stack([M[:, _I > _J].sum(1), M[:, _I == _J].sum(1), M[:, _I < _J].sum(1)], 1)


def m_over(M, line):
    return M[:, (_I + _J) > line].sum(1)


def reconcile(p3, over, iters=12):
    """Find (lambda_h, lambda_a, rho) whose scoreline grid reproduces the ensemble's 1X2 and over-2.5
    probabilities, so every derived market is coherent with the ensemble."""
    p3, over = np.asarray(p3, float), np.asarray(over, float)
    tot = np.interp(over, [.2, .35, .5, .65, .8], [1.7, 2.2, 2.68, 3.25, 4.1])
    sup = np.clip((p3[:, 0] - p3[:, 2]) * tot * .62, -.92 * tot, .92 * tot)
    x = np.stack([np.log((tot + sup) / 2), np.log((tot - sup) / 2), np.full(len(tot), -.05)], 1)
    tgt = np.stack([p3[:, 0], p3[:, 2], over], 1)

    def f(x):
        M = score_matrix(np.exp(x[:, 0]), np.exp(x[:, 1]), x[:, 2]); q = m_1x2(M)
        return np.stack([q[:, 0], q[:, 2], m_over(M, 2.5)], 1)
    lo, hi = np.array([-3., -3., -.25]), np.array([1.8, 1.8, .15])
    for _ in range(iters):
        r = f(x) - tgt
        if np.abs(r).max() < 1e-5:
            break
        J = np.stack([(f(x + e) - f(x - e)) / 2e-4 for e in np.eye(3) * 1e-4], 2)
        JT = J.transpose(0, 2, 1)
        step = np.linalg.solve(JT @ J + 1e-5 * np.eye(3), JT @ r[:, :, None])[:, :, 0]
        x = np.clip(x - np.clip(step, -.5, .5), lo, hi)
    return np.exp(x[:, 0]), np.exp(x[:, 1]), x[:, 2]


def simulate(lh, la, sh=0., sa=0., n=100_000, seed=0):
    """Model 09: Monte Carlo scorelines with log-normal parameter uncertainty."""
    r = np.random.default_rng(seed)
    a = r.poisson(lh * np.exp(sh * r.standard_normal(n) - sh * sh / 2))
    b = r.poisson(la * np.exp(sa * r.standard_normal(n) - sa * sa / 2))
    return a, b
