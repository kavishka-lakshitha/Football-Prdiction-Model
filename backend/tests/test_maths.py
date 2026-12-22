import numpy as np
import pytest
from fsl.ensemble import Calibrator, Pool, ece, logloss
from fsl.goals import m_1x2, m_over, reconcile, score_matrix, simulate
from fsl.market import devig, dutch, expected_value, fair_odds, leg_return, outcome_probs, settle, settle_slip
from fsl.optimizer import best_slip, brute_force, joint_interval, joint_prob_copula, solve


@pytest.mark.parametrize("m", ["proportional", "power", "shin"])
def test_devig(m):
    o = np.array([[1.5, 4.2, 7.0], [2.6, 3.2, 2.8], [1.05, 15., 40.]]); p = devig(o, m)
    assert np.allclose(p.sum(1), 1) and (p < 1 / o + 1e-9).all() and (np.argsort(p, 1) == np.argsort(1 / o, 1)).all()


def test_devig_fair_book_unchanged():
    for m in ("proportional", "power", "shin"): assert np.allclose(devig([[2., 4., 4.]], m), [[.5, .25, .25]], atol=1e-6)


def test_dutch_pays_the_same_either_way():
    o = dutch(2., 4.); s = np.array([1 / 2, 1 / 4]) * o
    assert np.isclose(s.sum(), 1) and np.allclose(s * [2, 4], o)


def test_grid_is_a_distribution_and_matches_monte_carlo():
    M = score_matrix(1.6, 1.1); assert np.isclose(M.sum(), 1)
    a, b = simulate(1.6, 1.1, n=400_000); q = m_1x2(M)[0]
    assert abs((a > b).mean() - q[0]) < .004 and abs((a + b > 2.5).mean() - m_over(M, 2.5)[0]) < .004


def test_dixon_coles_raises_low_draws():
    assert score_matrix(1.3, 1.1, -.1)[0, 0, 0] > score_matrix(1.3, 1.1, 0)[0, 0, 0]


def test_uncertainty_fattens_tails():
    assert m_over(score_matrix(1.4, 1.2, 0, .3, .3), 5.5)[0] > m_over(score_matrix(1.4, 1.2), 5.5)[0]


def test_reconcile_reproduces_targets():
    p = np.array([[.5, .26, .24], [.8, .13, .07], [.2, .28, .52]]); ov = np.array([.52, .66, .45])
    M = score_matrix(*reconcile(p, ov)); assert np.allclose(m_1x2(M), p, atol=.004) and np.allclose(m_over(M, 2.5), ov, atol=.004)


@pytest.mark.parametrize("mk,ln,hg,ag,out", [
    ("H", None, 2, 1, "win"), ("1X", None, 1, 1, "win"), ("X2", None, 1, 0, "loss"), ("12", None, 0, 0, "loss"), ("DNBH", None, 1, 1, "push"),
    ("DNBA", None, 0, 1, "win"), ("O", 2.5, 2, 1, "win"), ("U", 3, 2, 1, "push"), ("O", 2.75, 2, 1, "half_win"), ("O", 3.25, 2, 1, "half_loss"),
    ("U", 3.25, 2, 1, "half_win"), ("AHH", -1, 2, 1, "push"), ("AHH", -.75, 2, 1, "half_win"), ("AHH", -1.25, 2, 1, "half_loss"), ("AHA", 1.25, 2, 1, "half_win"),
    ("AHA", .5, 1, 1, "win"), ("AHH", 0, 0, 0, "push"), ("BTTS", None, 1, 1, "win"), ("NOBTTS", None, 1, 0, "win"), ("HTO0.5", None, 0, 2, "loss")])
def test_settlement(mk, ln, hg, ag, out): assert settle(mk, ln, hg, ag) == out


def test_postponed_is_void(): assert settle("H", None, None, None, "postponed") == "void" and settle("H", None, 2, 0, "abandoned") == "void"


def test_returns():
    assert [leg_return(o, 2.) for o in ("win", "half_win", "push", "void", "half_loss", "loss")] == [2, 1.5, 1, 1, .5, 0]


def test_slip_settlement():
    assert settle_slip([("win", 1.4), ("win", 1.4)]) == ("won", pytest.approx(1.96))
    assert settle_slip([("win", 1.4), ("void", 1.5)]) == ("won", pytest.approx(1.4))
    assert settle_slip([("win", 1.4), ("loss", 1.4)]) == ("lost", 0.) and settle_slip([("void", 1.4)]) == ("void", 1.)


def test_quarter_line_probabilities_and_fair_price():
    q = outcome_probs(score_matrix(1.5, 1.2)[0], "O", 2.75)
    assert np.isclose(sum(q.values()), 1) and set(q) == {"win", "half_win", "loss"} and abs(expected_value(q, fair_odds(q))) < 1e-9


def test_optimiser_equals_exhaustive_enumeration():
    r = np.random.default_rng(5)
    for _ in range(250):
        n = r.integers(2, 13); o = r.uniform(1.03, 2.2, n).round(2); p = np.clip(1 / o * r.uniform(.8, 1.15, n), .01, .99); m = r.integers(0, 9, n)
        for k in (None, 1, 2, 3, 4):
            b, a = brute_force(o, p, m, 1.95, 2., k); s = solve(o, p, m, 1.95, 2., k)
            assert (a is None) == (s is None)
            if s: assert np.isclose(s.prob, b, atol=1e-12) and 1.95 - 1e-6 <= s.odds <= 2 + 1e-6 and len(set(m[s.idx])) == len(s.idx) and s.proven


def test_optimiser_boundaries_and_infeasible():
    assert solve([2.], [.5], [1], 1.95, 2.).odds == 2. and solve([2.01], [.9], [1], 1.95, 2.) is None and solve([], [], [], 1.95, 2.) is None


def test_no_two_legs_from_one_match(): assert solve([1.4, 1.41], [.8, .8], [7, 7], 1.95, 2.) is None


def test_prefers_fewer_legs_on_a_tie():
    o, p, m = [1.4, 1.41, 1.98], [.7071, .7071, .4990], [1, 2, 3]
    assert len(solve(o, p, m, 1.95, 2.).idx) == 2 and len(best_slip(o, p, m, 1.95, 2., tol=.005).idx) == 1


def test_margin_compounds_with_legs():
    """With fair-minus-margin prices, more legs at the same total odds can only lose probability."""
    f = lambda k: (1 / (2 ** (1 / k)) / 1.05) ** k
    assert f(1) > f(2) > f(4)


def test_joint_interval_contains_product_and_widens():
    lo, hi = joint_interval([.7, .7], [.02, .02]); a, b = joint_interval([.7, .7], [.05, .05]); assert lo < .49 < hi and b - a > hi - lo


def test_correlated_legs_are_not_multiplied():
    assert abs(joint_prob_copula([.7, .7], 0.) - .49) < .005 and joint_prob_copula([.7, .7], .6) > .55


def test_calibration_repairs_overconfidence():
    r = np.random.default_rng(0); t = r.uniform(.2, .8, 20000); y = (r.random(20000) < t).astype(int); over = 1 / (1 + ((1 - t) / t) ** 2)
    for m in ("platt", "isotonic"): assert ece(Calibrator(m).fit(over[:10000], y[:10000]).predict(over[10000:]), y[10000:]) < ece(over[10000:], y[10000:]) / 2


def test_pool_ignores_noise_and_duplicates_do_not_add_confidence():
    r = np.random.default_rng(0); P = r.dirichlet([4, 3, 3], 15000); y = np.array([r.choice(3, p=q) for q in P]); N = r.dirichlet([4, 3, 3], 15000)
    a = Pool(["g", "n"]).fit(dict(g=P, n=N), y); b = Pool(["g", "h"]).fit(dict(g=P, h=P), y)
    assert a.w[0] > .85 and a.w[1] < .05 and .85 < b.w.sum() < 1.1 and (b.w >= 0).all()
    assert logloss(b.predict(dict(g=P, h=P)), y) == pytest.approx(logloss(P, y), abs=.002)
