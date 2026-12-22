"""Exact slip optimiser: branch and bound over a grouped (one selection per match) two-sided knapsack.

maximise  sum log p_i   subject to  log(min_odds) <= sum log o_i <= log(max_odds),  at most one selection per match.

With cost c = -log p and weight w = log o, items are sorted by c/w. From any partial slip the remaining weight must
be bought at a ratio no better than the next item's, which gives an admissible bound, so pruning never loses the
optimum. `brute_force` exists to verify this in tests."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from numba import njit

EPS = 1e-9


@njit(cache=True)
def _bnb(w, c, g, lo, hi, kmin, kmax, node_cap):
    n = len(w)
    best = np.inf
    bl = 0
    bsel = np.zeros(64, np.int64)
    sel = np.zeros(65, np.int64)
    W = np.zeros(65); C = np.zeros(65)
    pos = np.zeros(65, np.int64)
    d = 0
    nodes = 0
    while d >= 0:
        j = pos[d]
        need = lo - W[d]
        if j >= n or d >= kmax or C[d] + max(need, 0.0) * (c[j] / w[j]) >= best - 1e-12:
            d -= 1
            continue
        pos[d] = j + 1
        if W[d] + w[j] > hi:
            continue
        clash = False
        for q in range(d):
            if g[sel[q]] == g[j]:
                clash = True
                break
        if clash:
            continue
        nodes += 1
        if nodes > node_cap:
            return best, bl, bsel, nodes
        sel[d] = j
        W[d + 1] = W[d] + w[j]; C[d + 1] = C[d] + c[j]
        if W[d + 1] >= lo and d + 1 >= kmin and C[d + 1] < best:
            best = C[d + 1]; bl = d + 1
            for q in range(bl):
                bsel[q] = sel[q]
        if d + 1 < 64:
            pos[d + 1] = j + 1
            d += 1
    return best, bl, bsel, nodes


@dataclass
class Slip:
    idx: list
    odds: float
    prob: float          # product of the probabilities that were optimised
    nodes: int
    proven: bool


def solve(odds, prob, match, min_odds, max_odds, legs=None, max_legs=64, node_cap=20_000_000):
    """Best slip, or None. `legs` forces an exact number of selections."""
    odds, prob = np.asarray(odds, float), np.asarray(prob, float)
    ok = np.flatnonzero((odds > 1.0) & (odds <= max_odds * (1 + EPS)) & (prob > 0) & (prob < 1))
    if len(ok) == 0:
        return None
    w, c = np.log(odds[ok]), -np.log(prob[ok])
    o = np.argsort(c / w, kind="stable")
    ok, w, c = ok[o], w[o], c[o]
    g = np.unique(np.asarray(match)[ok], return_inverse=True)[1].astype(np.int64)
    kmin, kmax = (legs, legs) if legs else (1, min(max_legs, 64))
    b, k, s, nodes = _bnb(w, c, g, np.log(min_odds) - EPS, np.log(max_odds) + EPS, kmin, kmax, node_cap)
    if k == 0:
        return None
    ix = sorted(int(ok[i]) for i in s[:k])
    return Slip(ix, float(np.prod(odds[ix])), float(np.prod(prob[ix])), int(nodes), nodes <= node_cap)


def best_slip(odds, prob, match, min_odds, max_odds, tol=.005):
    """Overall optimum, then the smallest slip whose probability is within `tol` of it (statistical tie)."""
    top = solve(odds, prob, match, min_odds, max_odds)
    if top is None:
        return None
    for k in range(1, len(top.idx)):
        s = solve(odds, prob, match, min_odds, max_odds, max_legs=k)
        if s and s.prob >= top.prob - tol:
            return s
    return top


def brute_force(odds, prob, match, min_odds, max_odds, legs=None):
    best, arg = -1., None
    n = len(odds)
    for k in ([legs] if legs else range(1, n + 1)):
        for ix in combinations(range(n), k):
            if len({match[i] for i in ix}) < k:
                continue
            o = np.prod([odds[i] for i in ix])
            if min_odds - 1e-9 <= o <= max_odds + 1e-9:
                p = np.prod([prob[i] for i in ix])
                if p > best + 1e-15:
                    best, arg = p, ix
    return best, arg


def joint_interval(p, sigma, rho=.05, n=40_000, seed=0):
    """95% interval of the slip's win probability. Leg-level estimation errors share a common factor with
    correlation rho (league, season and model errors move together), so they do not simply average out."""
    p, sigma = np.asarray(p, float), np.asarray(sigma, float)
    r = np.random.default_rng(seed)
    z = np.sqrt(rho) * r.standard_normal((n, 1)) + np.sqrt(1 - rho) * r.standard_normal((n, len(p)))
    lp = np.log(p / (1 - p)) + z * sigma / (p * (1 - p))
    j = (1 / (1 + np.exp(-lp))).prod(1)
    return float(np.quantile(j, .025)), float(np.quantile(j, .975))


def joint_prob_copula(p, rho, n=200_000, seed=0):
    """P(all legs win) when outcomes are dependent, via a one-factor Gaussian copula with correlation rho."""
    from scipy.stats import norm
    p = np.asarray(p, float)
    r = np.random.default_rng(seed)
    z = np.sqrt(rho) * r.standard_normal((n, 1)) + np.sqrt(1 - rho) * r.standard_normal((n, len(p)))
    return float((z <= norm.ppf(p)).all(1).mean())
