"""Future information must never reach a prediction."""
import numpy as np
import pandas as pd
from fsl.evaluate import R_MODELS, O_MODELS, block_ci, calibrate, fit_pools, run_slips, streak, summary
from fsl.features import State, run


def league(n_days=260, seed=0):
    r = np.random.default_rng(seed); T = [f"T{i}" for i in range(12)]; rows = []
    for d in range(n_days):
        o = r.permutation(12)
        for i in range(0, 12, 2):
            rows.append(dict(div="E0", date=pd.Timestamp("2012-08-01") + pd.Timedelta(days=4 * d), home=T[o[i]], away=T[o[i + 1]], hg=float(r.poisson(1.5)), ag=float(r.poisson(1.1)),
                             hs=10., as_=9., hst=4., ast=3.))
    return pd.DataFrame(rows)


def test_features_ignore_same_day_and_future_results():
    d = league(); cut = d.date.iloc[len(d) // 2]; F, _ = run(d, State(first_fit="2012-08-01"), "2012-07-01")
    x = d.copy(); m = x.date >= cut; x.loc[m, "hg"] = 9.; x.loc[m, "ag"] = 0.
    G, _ = run(x, State(first_fit="2012-08-01"), "2012-07-01"); k = d.index[d.date <= cut]
    pd.testing.assert_frame_equal(F.loc[k], G.loc[k])
    assert not F.loc[d.index[d.date > cut + pd.Timedelta(days=30)]].equals(G.loc[d.index[d.date > cut + pd.Timedelta(days=30)]])


def test_row_order_within_a_day_has_negligible_effect():
    """The league home-advantage term is updated match by match, so same-day order moves ratings by a fraction of a point."""
    d = league(120); e = d.sample(frac=1, random_state=1).sort_values("date", kind="stable")
    F, _ = run(d, State(first_fit="2012-08-01"), "2012-07-01"); G, _ = run(e, State(first_fit="2012-08-01"), "2012-07-01")
    np.testing.assert_allclose(F.values, G.loc[F.index].values, atol=.5, rtol=0, equal_nan=True)


def test_serving_equals_training():
    d = league(); last = d.date.max(); F, _ = run(d, State(first_fit="2012-08-01"), "2012-07-01"); _, st = run(d[d.date < last], State(first_fit="2012-08-01"), "2012-07-01")
    r = d[d.date == last].iloc[0]; f = st.features("E0", r.home, r.away, last)
    np.testing.assert_allclose([f[c] for c in F.columns], F.loc[r.name].values, rtol=1e-7, equal_nan=True)


def test_pool_fit_uses_only_masked_seasons():
    r = np.random.default_rng(0); n = 3000
    d = pd.DataFrame(dict(season=np.repeat([2017, 2018, 2019], 1000), hg=r.poisson(1.5, n), ag=r.poisson(1.1, n), o_h=2.2, o_d=3.4, o_a=3.3, o_o25=1.9, o_u25=1.9))
    q = r.dirichlet([5, 3, 3], (len(R_MODELS), n)); O = pd.DataFrame({f"{m}_{k}": q[i][:, j] for i, m in enumerate(R_MODELS) for j, k in enumerate("HDA")})
    for m in O_MODELS: O[f"{m}_O"] = r.uniform(.3, .7, n)
    a = fit_pools(O, d, (d.season <= 2018).values); e = d.copy(); e.loc[e.season == 2019, ["hg", "ag"]] = [9, 0]; b = fit_pools(O, e, (e.season <= 2018).values)
    for k in a: np.testing.assert_array_equal(a[k].w, b[k].w)


def sel(n=60, days=10, seed=0):
    r = np.random.default_rng(seed); o = r.uniform(1.2, 2.2, n).round(2); p = np.clip(1 / o - .02, .05, .95)
    return pd.DataFrame(dict(slip_day=pd.Timestamp("2024-01-01") + pd.to_timedelta(np.repeat(np.arange(days), n // days), "D"), mid=np.arange(n), odds=o, max_odds=o, p=p, p_low=p - .01, p_mkt=p, won=r.random(n) < p, market="H"))


def test_slip_choice_does_not_depend_on_outcomes():
    s = sel(); a = run_slips(s, 1.95, 2.); t = s.assign(won=~s.won); b = run_slips(t, 1.95, 2.); assert a.ids.tolist() == b.ids.tolist()


def test_losing_days_are_all_kept():
    s = sel().assign(won=False); m = summary(run_slips(s, 1.95, 2.)); assert m["days"] == 10 and m["slips"] + m["no_bet"] == 10 and m["win_rate"] == 0 and m["roi"] == -1


def test_calibrator_never_sees_target_outcomes():
    c = sel(600, 10).rename(columns={"p": "p_ens"}); t = sel(60, 10, 1).rename(columns={"p": "p_ens"})
    a, _ = calibrate(c, t, {"H": "platt"}); b, _ = calibrate(c, t.assign(won=~t.won), {"H": "platt"}); np.testing.assert_array_equal(a.p, b.p)


def test_metrics():
    b = pd.DataFrame(dict(day=pd.date_range("2024-01-01", periods=4), legs=1, legs_won=[1, 0, 0, 1], odds=2., max_odds=2., p=.5, p_low=.5, p_mkt=.5, won=[True, False, False, True], proven=True, n_match=5))
    m = summary(b); assert m["roi"] == 0 and m["max_loss_streak"] == 2 and m["max_drawdown"] == 2 and m["win_rate"] == .5 and streak([1, 1, 0], 1) == 2


def test_block_interval_covers_mean():
    x = np.random.default_rng(0).random(700) < .5; lo, hi = block_ci(pd.date_range("2022-01-01", periods=700), x); assert lo < x.mean() < hi
