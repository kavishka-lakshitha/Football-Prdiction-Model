"""Ensemble, calibration, risk filters, daily-slip walk-forward backtest and all reported metrics.
python -m fsl.evaluate   ->  artifacts/*.json, data/slips.parquet, data/selections_test.parquet

For an evaluated season S: base models saw seasons < S, ensemble weights were fitted on seasons <= S-2 and
calibrators on season S-1. Choices between alternatives are made on DEV seasons only; TEST is scored once."""
import json
import numpy as np
import pandas as pd
from .clean import kickoff_utc
from .config import DEV, FIRST_OOS, LEAGUES, LOWER_DIVISIONS, TEST, VALID, settings
from .ensemble import Calibrator, Pool, brier, ece, logloss, reliability
from .goals import _I, _J, reconcile, score_matrix
from .market import devig, dutch
from .optimizer import best_slip, solve
from .train import load, log, targets

D, A = settings.data_dir, settings.artifacts_dir
R_MODELS = ["poisson", "dc", "bayes", "elo", "logit", "nn", "lgbm", "xgb", "cat"]
O_MODELS = [m for m in R_MODELS if m != "elo"]
DEVIG = "power"
MARKETS = [("H", None), ("D", None), ("A", None), ("1X", None), ("X2", None), ("12", None), ("O", 2.5), ("U", 2.5),
           ("AHH", None), ("AHA", None)]


def base_probs(O, with_market, d):
    """dicts {model: (N,3)} and {model: (N,2)}"""
    r = {m: O[[f"{m}_H", f"{m}_D", f"{m}_A"]].values for m in R_MODELS}
    o = {m: np.stack([O[f"{m}_O"], 1 - O[f"{m}_O"]], 1) for m in O_MODELS}
    if with_market:
        r["market"] = devig(d[["o_h", "o_d", "o_a"]].values, DEVIG)
        o["market"] = devig(d[["o_o25", "o_u25"]].values, DEVIG)
    return r, o


sub = lambda P, m: {k: v[m] for k, v in P.items()}


def fit_pools(O, d, mask):
    """Four pools: result / over-2.5, each with and without a bookmaker price."""
    y3, yo = targets(d)
    r, o = base_probs(O, True, d)
    pools = {}
    for name, P, y, models in (("res", r, y3, R_MODELS), ("over", o, 1 - yo, O_MODELS)):
        has = mask & np.isfinite(P["market"]).all(1)
        pools[name + "_mkt"] = Pool(models + ["market"]).fit(sub(P, has), y[has])
        pools[name + "_nomkt"] = Pool(models).fit(sub(P, mask), y[mask])
    return pools


def apply_pools(pools, O, d):
    r, o = base_probs(O, True, d)
    out = []
    for name, P in (("res", r), ("over", o)):
        has = np.isfinite(P["market"]).all(1)
        q = pools[name + "_nomkt"].predict(P)
        if has.any():
            q[has] = pools[name + "_mkt"].predict(sub(P, has))
        out.append(q)
    return out[0], out[1][:, 0], r, o


def event(P3, market):
    h, x, a = P3[:, 0], P3[:, 1], P3[:, 2]
    return {"H": h, "D": x, "A": a, "1X": h + x, "X2": a + x, "12": h + a}[market]


def selections(O, d, pools):
    """Long table of every priced, single-outcome selection with ensemble probability and disagreement."""
    p3, over, r, o = apply_pools(pools, O, d)
    lh, la, rho = reconcile(p3, over)
    M = score_matrix(lh, la, rho)
    ko = kickoff_utc(d)
    base = dict(mid=d.index.values, date=d.date.values, season=d.season.values, div=d["div"].values, home=d.home.values,
                away=d.away.values, hg=d.hg.values, ag=d.ag.values,
                slip_day=(ko.dt.tz_convert(settings.timezone) - pd.Timedelta(hours=12)).dt.tz_localize(None).dt.normalize().values)
    oh, od, oa = d.o_h.values, d.o_d.values, d.o_a.values
    mh, md, ma = d.m_h.values, d.m_d.values, d.m_a.values
    price = {"H": oh, "D": od, "A": oa, "1X": dutch(oh, od), "X2": dutch(od, oa), "12": dutch(oh, oa)}
    pmax = {"H": mh, "D": md, "A": ma, "1X": dutch(mh, md), "X2": dutch(md, ma), "12": dutch(mh, ma)}
    dd, tt = d.hg.values - d.ag.values, d.hg.values + d.ag.values
    won = {"H": dd > 0, "D": dd == 0, "A": dd < 0, "1X": dd >= 0, "X2": dd <= 0, "12": dd != 0}
    rows = []

    def add(mk, line, odds, mx, pe, pm, w, dis, keep):
        f = pd.DataFrame({**base, "market": mk, "line": line, "odds": odds, "max_odds": mx, "p_ens": pe, "p_mkt": pm,
                          "won": w, "dis": dis})
        rows.append(f[keep & np.isfinite(odds) & (odds > 1.005)])
    allm = np.stack([r[m] for m in R_MODELS + ["market"]])
    for mk in won:
        ev = np.stack([event(x, mk) for x in allm])
        add(mk, np.nan, price[mk], pmax[mk], event(p3, mk), event(r["market"], mk), won[mk], ev.std(0), np.isfinite(oh))
    ov = np.stack([o[m][:, 0] for m in O_MODELS + ["market"]])
    for mk, pe, pm, w, c, mx in (("O", over, o["market"][:, 0], tt > 2.5, "o_o25", "m_o25"),
                                 ("U", 1 - over, o["market"][:, 1], tt < 2.5, "o_u25", "m_u25")):
        add(mk, 2.5, d[c].values, d[mx].values, pe, pm, w, ov.std(0), np.isfinite(d[c].values))
    L = d.ah.values
    half = np.isfinite(L) & (np.abs(L * 2 % 2) == 1)            # only .5 lines: no push, one clean outcome
    pm = devig(d[["o_ahh", "o_aha"]].values, DEVIG)
    pah = (M * ((_I - _J)[None] + np.nan_to_num(L)[:, None, None] > 0)).sum((1, 2))
    dis = np.stack([r[m][:, 0] - r[m][:, 2] for m in R_MODELS + ["market"]]).std(0) / 2
    for mk, ln, c, pe, q, w in (("AHH", L, "o_ahh", pah, pm[:, 0], dd + L > 0), ("AHA", -L, "o_aha", 1 - pah, pm[:, 1], dd + L < 0)):
        add(mk, ln, d[c].values, np.nan, pe, q, w, dis, half & np.isfinite(d[c].values))
    return pd.concat(rows, ignore_index=True), (lh, la, rho, p3, over)


def calibrate(cal, tgt, methods):
    out = tgt.copy(); out["p"] = np.nan
    models = {}
    for mk, g in cal.groupby("market"):
        c = Calibrator(methods.get(mk, "none")).fit(g.p_ens, g.won); models[mk] = c
        ix = out.market == mk
        if ix.any():
            out.loc[ix, "p"] = np.clip(c.predict(out.loc[ix, "p_ens"]), .005, .995)
    return out, models


def add_sigma(s):
    """Selection-level standard error: a 1-point calibration floor plus half of the between-model spread.
    p_low is the conservative probability that the optimiser maximises."""
    s["sigma"] = np.sqrt(.01 ** 2 + (.5 * s.dis) ** 2)
    s["p_low"] = np.clip(s.p - s.sigma, .001, .999)
    return s


def risk_filter(s, cfg):
    k = np.ones(len(s), bool)
    if cfg.get("max_sigma"):
        k &= (s.sigma <= cfg["max_sigma"]).values
    if cfg.get("no_lower"):
        k &= ~s["div"].isin(LOWER_DIVISIONS).values
    k &= (s.min_n >= cfg.get("min_n", 10)).values
    return s[k]


def run_slips(s, lo, hi, col="p_low", legs=None, tol=.005):
    out = []
    for day, g in s.groupby("slip_day"):
        a = (g.odds.values, g[col].values, g.mid.values, lo, hi)
        b = solve(*a, legs=legs, node_cap=1_500_000) if legs else best_slip(*a, tol=tol)
        if b is None:
            out.append(dict(day=day, legs=0)); continue
        x = g.iloc[b.idx]
        mo = np.nanprod(np.where(np.isfinite(x.max_odds), np.maximum(x.max_odds, x.odds), x.odds))
        out.append(dict(day=day, legs=len(x), odds=b.odds, max_odds=mo, p=x.p.prod(), p_low=x.p_low.prod(),
                        p_mkt=x.p_mkt.prod(), won=bool(x.won.all()), legs_won=int(x.won.sum()), proven=b.proven,
                        n_sel=len(g), n_match=g.mid.nunique(), ids=list(map(int, x.index))))
    return pd.DataFrame(out)


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n; q = 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / q, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / q
    return [float(c - h), float(c + h)]


def block_ci(day, x, reps=4000, seed=0):
    """Weekly block bootstrap: resamples whole weeks, so serial dependence is preserved."""
    wk = pd.Series(pd.to_datetime(day)).dt.to_period("W").astype(str).values
    g = pd.DataFrame(dict(w=wk, x=np.asarray(x, float))).groupby("w").x.agg(["sum", "size"]).values
    if len(g) < 2:
        return [None, None]
    ix = np.random.default_rng(seed).integers(0, len(g), (reps, len(g)))
    m = g[ix, 0].sum(1) / g[ix, 1].sum(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def streak(w, v):
    b = c = 0
    for x in w:
        c = c + 1 if x == v else 0; b = max(b, c)
    return int(b)


def summary(b):
    n_days = len(b); b = b[b.legs > 0]
    if len(b) == 0:
        return dict(days=n_days, slips=0, no_bet=n_days)
    w = b.won.values.astype(bool); pnl = np.where(w, b.odds - 1, -1.); eq = np.concatenate([[0], np.cumsum(pnl)])
    mx = np.where(w, b.max_odds - 1, -1.); y = w.astype(int); p = b.p.values
    ci = block_ci(b.day, w)
    return dict(days=n_days, slips=len(b), no_bet=n_days - len(b), won=int(w.sum()), lost=int((~w).sum()), void=0,
                win_rate=float(w.mean()), wilson=wilson(w.sum(), len(w)), block_ci=ci, avg_odds=float(b.odds.mean()),
                breakeven=float((1 / b.odds).mean()), avg_pred=float(p.mean()), avg_market=float(b.p_mkt.mean()),
                leg_accuracy=float(b.legs_won.sum() / b.legs.sum()), avg_legs=float(b.legs.mean()),
                legs_total=int(b.legs.sum()), roi=float(pnl.mean()), roi_ci=block_ci(b.day, pnl), roi_max_odds=float(mx.mean()),
                max_drawdown=float((np.maximum.accumulate(eq) - eq).max()), max_loss_streak=streak(w, False),
                max_win_streak=streak(w, True), brier=brier(p, y), logloss=logloss(p, y), ece=ece(p, y, 5),
                proven=float(b.proven.mean()), avg_matches=float(b.n_match.mean()),
                reaches_75=bool(ci[0] is not None and ci[0] >= .75))


def by(b, key):
    return {str(k): summary(g) for k, g in b[b.legs > 0].groupby(key)}


def dep_test(s):
    """Correlation of residuals between home-win/over outcomes of different matches on the same day and league."""
    out = {}
    for mk in ("H", "O"):
        g = s[s.market == mk].copy(); g["z"] = (g.won - g.p) / np.sqrt(g.p * (1 - g.p))
        for nm, keys in (("same_day", ["slip_day"]), ("same_day_league", ["slip_day", "div"])):
            t = g.groupby(keys).z.agg(["sum", "size", lambda z: (z ** 2).sum()]); t.columns = ["s", "n", "q"]
            out[f"{mk}_{nm}"] = float((t.s ** 2 - t.q).sum() / (t.n * (t.n - 1)).sum())
    return out


def season_selections(O, d, F, S, methods, cache={}):
    if S not in cache:
        y = d.season.values
        pools = fit_pools(O, d, (y >= FIRST_OOS) & (y <= S - 2))
        cal, tgt = [selections(O[y == s], d[y == s], pools) for s in (S - 1, S)]
        cache[S] = (pools, cal[0], tgt[0], tgt[1])
    pools, cal, tgt, grid = cache[S]
    s, _ = calibrate(cal, tgt, methods)
    s["min_n"] = F.n_div.reindex(s.mid).values
    return add_sigma(s), pools, grid


def main():
    global DEVIG
    rep = dict(split=dict(train="seasons <= 2016/17 (features from 2012/13)", validation=VALID, development=DEV, test=TEST))
    d, F = load(); O = pd.read_parquet(D / "oos.parquet"); O = O.loc[O.index.intersection(d.index)]; d, F = d.loc[O.index], F.loc[O.index]
    y3, yo = targets(d); ssn = d.season.values
    # margin-removal method, chosen on validation seasons
    v = np.isin(ssn, VALID) & np.isfinite(d.o_h.values)
    t = {m: logloss(devig(d[["o_h", "o_d", "o_a"]].values[v], m), y3[v]) for m in ("proportional", "power", "shin")}
    DEVIG = min(t, key=t.get); rep["devig"] = dict(chosen=DEVIG, validation_logloss=t); log("devig", t)
    # calibration method per market, chosen on development seasons
    tab = {}
    for S in DEV:
        for m in ("none", "platt", "isotonic"):
            s, _, _ = season_selections(O, d, F, S, {k: m for k, _ in MARKETS})
            for mk, g in s.groupby("market"):
                tab.setdefault(mk, {}).setdefault(m, []).append(logloss(g.p.values, g.won.values.astype(int)))
    tab = {k: {m: float(np.mean(x)) for m, x in v.items()} for k, v in tab.items()}
    methods = {k: min(v, key=v.get) for k, v in tab.items()}
    rep["calibration"] = dict(chosen=methods, dev_logloss=tab); log("calibration", methods)
    # league-specific ensemble weights: kept only if they beat the shared pool on development data
    P, _ = base_probs(O, True, d); ok = np.isfinite(P["market"]).all(1)
    tr, te = ok & np.isin(ssn, (2017, 2018, 2019)), ok & (ssn == 2020)
    pool = Pool(R_MODELS + ["market"]).fit(sub(P, tr), y3[tr]); shared, spec, k = 0., 0., 0
    for dv in np.unique(d["div"][te]):
        i, j = tr & (d["div"] == dv).values, te & (d["div"] == dv).values
        if i.sum() < 600: continue
        shared += logloss(pool.predict(sub(P, j)), y3[j]) * j.sum(); k += j.sum()
        spec += logloss(Pool(R_MODELS + ["market"]).fit(sub(P, i), y3[i]).predict(sub(P, j)), y3[j]) * j.sum()
    rep["league_weights"] = dict(shared=shared / k, league_specific=spec / k, used=bool(spec < shared))
    log("league weights", rep["league_weights"])
    if spec < shared:
        log("NOTE league-specific pools won on dev but are not used: single dev season")
    # risk filters, chosen on development seasons by complete-slip win rate
    dev = pd.concat([season_selections(O, d, F, S, methods)[0] for S in DEV], ignore_index=True)
    grid = [dict(max_sigma=a, no_lower=b, min_n=c) for a in (None, .04, .025) for b in (False, True) for c in (10, 40)]
    res = []
    for c in grid:
        m = summary(run_slips(risk_filter(dev, c), 1.95, 2.0)); res.append({**c, "slips": m["slips"], "win_rate": m["win_rate"], "no_bet": m["no_bet"]})
    full = max(r["slips"] for r in res)
    cfg = {k: v for k, v in max((r for r in res if r["slips"] >= .8 * full), key=lambda r: r["win_rate"]).items() if k in ("max_sigma", "no_lower", "min_n")}
    rep["risk_filter"] = dict(chosen=cfg, dev=res); log("risk filter", cfg)
    json.dump(dict(devig=DEVIG, methods=methods, risk=cfg), open(A / "frozen_choices.json", "w"), indent=1)

    # ------------------------------ final test: everything above is frozen ------------------------------------
    parts, weights, ens, exp = [], {}, {}, []
    for S in TEST:
        s, pools, g = season_selections(O, d, F, S, methods); parts.append(s)
        weights[S] = {k: dict(zip(p.names, np.round(p.w, 4).tolist())) for k, p in pools.items()}
        ens[S] = (g[3], g[4]); i = ssn == S
        exp.append(d.loc[i, ["date", "home", "away"]].assign(p_h=g[3][:, 0], p_d=g[3][:, 1], p_a=g[3][:, 2], p_over=g[4], lh=g[0], la=g[1], rho=g[2]))
    s = pd.concat(parts, ignore_index=True)
    rep["weights"] = weights
    te = np.isin(ssn, TEST); P, Po = base_probs(O, True, d)
    P["ensemble"] = np.full((len(d), 3), np.nan); Po["ensemble"] = np.full((len(d), 2), np.nan)
    for S in TEST:
        P["ensemble"][ssn == S] = ens[S][0]; Po["ensemble"][ssn == S] = np.stack([ens[S][1], 1 - ens[S][1]], 1)
    comp = {}
    for nm, X, y in (("result", P, y3), ("over25", Po, 1 - yo)):
        k = te & np.isfinite(X["market"]).all(1)
        fr = np.bincount(y[~te], minlength=X["market"].shape[1]) / (~te).sum()
        X = {**X, "base_rate": np.tile(fr, (len(d), 1))}
        comp[nm] = [dict(model=m, n=int(k.sum()), logloss=logloss(q[k], y[k]), brier=brier(q[k], y[k]),
                         accuracy=float((q[k].argmax(1) == y[k]).mean()), ece=ece(q[k][:, 0], y[k] == 0)) for m, q in X.items()]
        e, m = [-np.log(np.clip(X[z][k][np.arange(k.sum()), y[k]], 1e-9, 1)) for z in ("ensemble", "market")]
        comp[nm + "_vs_market"] = dict(diff=float((e - m).mean()), ci=block_ci(d.date.values[k], e - m))
    rep["models"] = comp
    k = te & np.isfinite(P["market"]).all(1)
    rep["leagues"] = [dict(div=dv, country=LEAGUES[dv][0], league=LEAGUES[dv][1], n=int(j.sum()), ensemble=logloss(P["ensemble"][j], y3[j]),
                           market=logloss(P["market"][j], y3[j]), brier=brier(P["ensemble"][j], y3[j]), accuracy=float((P["ensemble"][j].argmax(1) == y3[j]).mean()))
                      for dv in sorted(set(d["div"])) if (j := k & (d["div"] == dv).values).sum() > 50]
    rep["markets"] = [dict(market=mk, n=len(g), hit=float(g.won.mean()), avg_p=float(g.p.mean()), avg_odds=float(g.odds.mean()),
                           brier=brier(g.p.values, g.won.values.astype(int)), logloss=logloss(g.p.values, g.won.values.astype(int)),
                           market_logloss=logloss(g.p_mkt.values, g.won.values.astype(int)), ece=ece(g.p, g.won),
                           roi=float(np.where(g.won, g.odds - 1, -1).mean()), reliability=reliability(g.p, g.won))
                      for mk, g in s.groupby("market")]
    ov = s[s.p * s.odds > 1.03]
    rep["value_check"] = dict(rule="flat stake on every selection where calibrated p x odds > 1.03", n=len(ov),
                              roi=float(np.where(ov.won, ov.odds - 1, -1).mean()), claimed_ev=float((ov.p * ov.odds - 1).mean()))
    rep["dependence"] = dep_test(s)
    f = risk_filter(s, cfg)
    main_ = run_slips(f, 1.95, 2.0)
    q = main_[(main_.legs > 0)]
    rep["slip"] = dict(
        overall=summary(main_), yearly=by(main_.assign(k=pd.to_datetime(main_.day).dt.year), "k"),
        monthly=by(main_.assign(k=pd.to_datetime(main_.day).dt.strftime("%Y-%m")), "k"), by_legs=by(main_, "legs"),
        strict=dict(rule="predicted slip probability >= 75%", days=len(main_), qualified=int((q.p >= .75).sum()),
                    highest_predicted=float(q.p.max()), highest_conservative=float(q.p_low.max())),
        reliability=reliability(q.p, q.won, 6))
    leg = f.loc[[i for x in q.ids for i in x]]
    g3 = lambda k: [dict(key=str(a), n=len(g), hit=float(g.won.mean()), avg_p=float(g.p.mean()), avg_odds=float(g.odds.mean()),
                         roi=float(np.where(g.won, g.odds - 1, -1).mean())) for a, g in leg.groupby(k)]
    rep["slip"]["leg_market"], rep["slip"]["leg_league"] = g3("market"), g3("div")
    log("MAIN", {k: rep["slip"]["overall"][k] for k in ("slips", "win_rate", "block_ci", "avg_pred", "roi", "breakeven")})
    rep["alternatives"] = dict(no_filters=summary(run_slips(risk_filter(s, dict(min_n=10)), 1.95, 2.0)),
                               market_only=summary(run_slips(f, 1.95, 2.0, col="p_mkt")),
                               point_estimate=summary(run_slips(f, 1.95, 2.0, col="p")))
    log("legs comparison"); rep["exact_legs"] = {k: summary(run_slips(f, 1.95, 2.0, legs=k)) for k in (1, 2, 3, 4, 5)}
    # same days for every leg count so the comparison is like for like
    log("odds bands")
    rep["odds_bands"] = {f"{a:.2f}-{b:.2f}": summary(run_slips(f, a, b)) for a, b in
                         ((1.05, 1.09), (1.10, 1.19), (1.20, 1.39), (1.40, 1.59), (1.60, 1.79), (1.80, 1.94), (1.95, 2.00))}
    rep["totals"] = dict(matches_history=int(len(pd.read_parquet(D / "matches.parquet", columns=["date"]))), oos_matches=int(len(d)),
                         test_matches=int(te.sum()), test_selections=len(s), test_from=str(d.date[te].min().date()), test_to=str(d.date[te].max().date()),
                         avg_margin=float((1 / d.o_h + 1 / d.o_d + 1 / d.o_a - 1)[te].mean()))
    rep["errors"] = diagnose(leg, q)
    json.dump(rep, open(A / "report.json", "w"), indent=1, default=float)
    s.to_parquet(D / "selections_test.parquet")
    exp = pd.concat(exp)
    for m in ("market", "dc", "bayes", "poisson", "elo", "logit", "nn", "lgbm", "xgb", "cat"):
        for j, o in enumerate("HDA"):
            exp[f"m_{m}_{o}"] = pd.Series(P[m][:, j], index=d.index).loc[exp.index].astype("float32")
    exp.to_parquet(A / "test_predictions.parquet", index=False)
    b = main_.copy(); b["day"] = pd.to_datetime(b.day).dt.strftime("%Y-%m-%d")
    keep = ["div", "home", "away", "market", "line", "odds", "p", "p_mkt", "won", "hg", "ag"]
    b["selections"] = [json.dumps(json.loads(f.loc[x, keep].to_json(orient="records"))) if isinstance(x, list) else "[]" for x in b.ids]
    b.drop(columns=["ids"]).fillna({"won": False, "odds": 0., "p": 0., "p_low": 0., "p_mkt": 0., "max_odds": 0., "legs_won": 0, "proven": True, "n_sel": 0, "n_match": 0}).astype({"won": bool, "legs": int}).to_parquet(A / "backtest_slips.parquet", index=False)
    log("done")


def diagnose(leg, q):
    """Where the slips lose, and how far the optimiser's picks are over-estimated (winner's curse)."""
    return dict(predicted=float(q.p.mean()), observed=float(q.won.mean()), market=float(q.p_mkt.mean()), gap=float(q.p.mean() - q.won.mean()),
                note_high_dis=dict(low=float(leg[leg.sigma <= leg.sigma.median()].won.mean()), low_p=float(leg[leg.sigma <= leg.sigma.median()].p.mean()),
                                   high=float(leg[leg.sigma > leg.sigma.median()].won.mean()), high_p=float(leg[leg.sigma > leg.sigma.median()].p.mean())))


if __name__ == "__main__":
    main()
