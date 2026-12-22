"""Production bundle: fit on all history, save, load, and predict arbitrary fixtures."""
import json
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
from .basemodels import Base, design
from .config import settings
from .ensemble import Calibrator
from . import evaluate as ev
from .goals import MAXG, reconcile, score_matrix, simulate
from .market import GRID_MARKETS, devig, dutch, expected_value, fair_odds, label, outcome_probs
from .train import ALGOS, cats, goal_probs, load, log, targets

D, A = settings.data_dir, settings.artifacts_dir


def fit_bases(d, F):
    """Base models and pools for serving. `d`/`F` hold only matches the caller allows the models to see."""
    X, C, (y3, yo) = design(F), cats(d), targets(d)
    tree = json.load(open(A / "tree_tuning.json"))["best"]
    return {(a, t): Base(a, t, tree).fit(X, y3 if t == "res" else yo, C) for a in ALGOS for t in ("res", "over") if (a, t) != ("elo", "over")}


def base_predict(bases, F, C):
    X = design(F); out = {}
    for (a, t), m in bases.items():
        p = m.predict(X, C)
        out.update({f"{a}_{k}": p[:, i] for i, k in enumerate("HDA")} if t == "res" else {f"{a}_O": p})
    return pd.concat([pd.DataFrame(out, index=F.index), goal_probs(F)], axis=1)


def build(version=None):
    fr = json.load(open(A / "frozen_choices.json")); ev.DEVIG = fr["devig"]
    d, F = load(); O = pd.read_parquet(D / "oos.parquet"); O = O.loc[O.index.intersection(d.index)]; do = d.loc[O.index]; last = int(do.season.max())
    pools = ev.fit_pools(O, do, (do.season <= last - 2).values)
    m = (do.season >= last - 1).values
    cal, _ = ev.selections(O[m], do[m], pools)
    cals = {k: Calibrator(fr["methods"].get(k, "none")).fit(g.p_ens, g.won) for k, g in cal.groupby("market")}
    b = dict(version=version or "v" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M"), trained_to=str(d.date.max().date()), n_train=len(d),
             bases=fit_bases(d, F), pools=pools, calibrators=cals, frozen=fr)
    joblib.dump(b, A / f"model-{b['version']}.joblib", compress=3)
    log("production bundle", b["version"], b["trained_to"])
    return b


ODDCOL = {("H", None): "o_h", ("D", None): "o_d", ("A", None): "o_a", ("O", 2.5): "o_o25", ("U", 2.5): "o_u25"}


def predict(bundle, state, fixtures, day=None):
    """fixtures: list of dicts (div, home, away, date, prices={(market,line):odds}). One result dict each."""
    if not fixtures:
        return []
    ev.DEVIG = bundle["frozen"]["devig"]
    F = pd.DataFrame([state.features(f["div"], f["home"], f["away"], pd.Timestamp(f["date"])) for f in fixtures])
    d = pd.DataFrame([{**{k: f[k] for k in ("div", "home", "away")}, "date": pd.Timestamp(f["date"]),
                       **{c: f.get("prices", {}).get(k, np.nan) for k, c in ODDCOL.items()}} for f in fixtures])
    res = [None] * len(fixtures)
    ok = (F.dc_lh.notna() & F.bayes_lh.notna() & F.poisson_lh.notna() & (F.n_h >= 5) & (F.n_a >= 5)).values
    for i in np.flatnonzero(~ok):
        res[i] = dict(sufficient=False, reason="Fewer than 5 recorded matches for one of the teams, or no fitted goal model for this league")
    if ok.any():
        Fo, do = F[ok].reset_index(drop=True), d[ok].reset_index(drop=True)
        for c in ("o_h", "o_d", "o_a", "o_o25", "o_u25"):
            do[c] = do[c].astype(float)
        O = base_predict(bundle["bases"], Fo, cats(do))
        p3, over, r, o = ev.apply_pools(bundle["pools"], O, do)
        lh, la, rho = reconcile(p3, over); M = score_matrix(lh, la, rho)
        for j, i in enumerate(np.flatnonzero(ok)):
            res[i] = _describe(bundle, fixtures[i], Fo.iloc[j], do.iloc[j], p3[j], over[j], {k: v[j] for k, v in r.items()},
                               {k: v[j] for k, v in o.items()}, M[j], (lh[j], la[j], rho[j]))
    return res


def _describe(b, fx, f, d, p3, over, r, o, M, lam):
    prices = dict(fx.get("prices", {}))
    lines = [k for k in prices if k[0] in ("AHH", "AHA", "O", "U") and k not in GRID_MARKETS]
    pr = lambda *k: prices.get(k)
    if pr("H", None) and pr("D", None) and pr("A", None):          # prices reachable by splitting the stake
        for mk, (x, y) in {"1X": "HD", "X2": "DA", "12": "HA"}.items():
            prices.setdefault((mk, None), float(dutch(pr(x, None), pr(y, None)))); fx.setdefault("dutched", set()).add(mk)
    allr = np.stack([v for v in r.values() if np.isfinite(v).all()]); allo = np.array([v[0] for v in o.values() if np.isfinite(v).all()])
    sims = simulate(f.bayes_lh, f.bayes_la, f.bayes_sh, f.bayes_sa)
    rows = []
    for mk, ln in GRID_MARKETS + sorted(set(lines), key=str):
        q = outcome_probs(M, mk, ln); win = q.get("win", 0) + q.get("half_win", 0)
        if mk in ("H", "D", "A", "1X", "X2", "12"):
            win = float(ev.event(p3[None], mk)[0]); dis = ev.event(allr, mk).std()
        elif mk in ("O", "U"):
            dis = allo.std()
            win = win if ln != 2.5 else float(over if mk == "O" else 1 - over)
        elif mk in ("AHH", "AHA"):
            dis = (allr[:, 0] - allr[:, 2]).std() / 2
        else:
            dis = max(allr[:, 0].std(), allo.std())
        single = not (q.get("push", 0) + q.get("half_win", 0) + q.get("half_loss", 0) > 1e-12)
        cal = b["calibrators"].get(mk) if (mk not in ("O", "U") or ln == 2.5) else None
        p = float(np.clip(cal.predict([win])[0], .005, .995)) if cal and single else float(win)
        sg = float(np.sqrt(.01 ** 2 + (.5 * dis) ** 2)); price = prices.get((mk, ln))
        mp = None
        if mk in ("H", "D", "A", "1X", "X2", "12") and np.isfinite(r["market"]).all(): mp = float(ev.event(r["market"][None], mk)[0])
        if mk in ("O", "U") and ln == 2.5 and np.isfinite(o["market"]).all(): mp = float(o["market"][0 if mk == "O" else 1])
        if mk in ("AHH", "AHA"):
            other = prices.get(("AHA" if mk == "AHH" else "AHH", -ln))
            if price and other: mp = float(devig([[price, other]], ev.DEVIG)[0, 0])
        qq = {"win": p, "loss": 1 - p} if single else q
        rows.append(dict(market=mk, line=ln, label=label(mk, ln), p_model=float(win), p=p, sigma=sg, p_low=max(p - sg, .001),
                         fair_odds=float(fair_odds(qq)), odds=price, dutched=mk in fx.get("dutched", ()), raw_implied=1 / price if price else None,
                         p_market=mp, ev=float(expected_value(qq, price)) if price else None, single_outcome=single, outcomes=q,
                         price_validated=mk in ("H", "D", "A", "1X", "X2", "12", "AHH", "AHA") or ln == 2.5))
    top = np.dstack(np.unravel_index(np.argsort(-M.ravel())[:8], M.shape))[0]
    num = lambda k: None if f[k] != f[k] else round(float(f[k]), 3)
    return dict(sufficient=True, probs=dict(H=float(p3[0]), D=float(p3[1]), A=float(p3[2]), over25=float(over)),
                xg=dict(home=float(lam[0]), away=float(lam[1]), rho=float(lam[2]), sd_home=float(f.bayes_sh), sd_away=float(f.bayes_sa)),
                models={k: dict(H=float(v[0]), D=float(v[1]), A=float(v[2]), over25=float(o[k][0]) if k in o and np.isfinite(o[k][0]) else None)
                        for k, v in r.items() if np.isfinite(v).all()},
                monte_carlo=dict(n=len(sims[0]), H=float((sims[0] > sims[1]).mean()), D=float((sims[0] == sims[1]).mean()), A=float((sims[0] < sims[1]).mean()),
                                 over25=float((sims[0] + sims[1] > 2.5).mean()), se=float(.5 / np.sqrt(len(sims[0])))),
                grid=[[round(float(x), 5) for x in row[:7]] for row in M[:7]], top_scores=[dict(score=f"{i}-{j}", p=float(M[i, j])) for i, j in top],
                markets=rows, min_matches=int(f.n_div), features={k: num(k) for k in (
                    "elo_h", "elo_a", "elo_d", "rest_h", "rest_a", "cong_h", "cong_a", "gf5_h", "ga5_h", "pts5_h", "gf5_a", "ga5_a", "pts5_a", "gf10_h", "ga10_h", "pts10_h",
                    "gf10_a", "ga10_a", "pts10_a", "gf20_h", "ga20_h", "pts20_h", "gf20_a", "ga20_a", "pts20_a", "gfV_h", "gaV_h", "ptsV_h", "gfV_a", "gaV_a", "ptsV_a",
                    "cs_h", "cs_a", "fts_h", "fts_a", "stf10_h", "sta10_h", "stf10_a", "sta10_a", "sppg_h", "sppg_a")})


def load_bundle(path=None):
    p = path or sorted(A.glob("model-*.joblib"))[-1]
    return joblib.load(p)


if __name__ == "__main__":
    build()
