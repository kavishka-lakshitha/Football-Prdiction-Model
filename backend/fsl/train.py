"""Training pipeline.  python -m fsl.train [features|tune|oos|all]
Every stage writes to data/ so it can be resumed. Nothing here ever scores the final-test seasons."""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import joblib
import numpy as np
import optuna
import pandas as pd
from .basemodels import Base, design
from .clean import load_history
from .config import FIRST_OOS, TEST, TRAIN_END, VALID, country_of, settings
from .ensemble import logloss
from .features import State, run
from .goals import m_1x2, m_over, score_matrix

D = settings.data_dir
ALGOS = ("elo", "logit", "nn", "lgbm", "xgb", "cat")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _country(args):
    df, kw, start = args
    return run(df, State(**kw), start)


def _grid(args):
    df, kw = args
    F, _ = run(df[df.season <= max(VALID)], State(first_fit="2017-06-20", **kw), "2017-07-01")
    d = df.loc[F.index]; ok = F.dc_lh.notna()
    y = np.where(d.hg > d.ag, 0, np.where(d.hg == d.ag, 1, 2))[ok]
    M = score_matrix(F.dc_lh[ok], F.dc_la[ok], F.dc_rho[ok])
    return kw, logloss(m_1x2(M), y) + logloss(m_over(M, 2.5), ((d.hg + d.ag) > 2.5).astype(int).values[ok]), int(ok.sum())


def stage_features():
    df, rep = load_history(D / "Matches.csv")
    json.dump(rep, open(D / "clean_report.json", "w"), indent=1)
    df["country"] = df["div"].map(country_of)
    with ProcessPoolExecutor(2) as ex:
        sub = df[df.country.isin(["England", "Spain", "Germany", "Scotland"])]
        parts = [g.drop(columns="country") for _, g in sub.groupby("country")]
        grid = [dict(half_life=h, ridge=r) for h in (240., 390., 600.) for r in (3., 8.)]
        res = {}
        for kw, l, n in ex.map(_grid, [(p, kw) for kw in grid for p in parts]):
            res.setdefault((kw["half_life"], kw["ridge"]), []).append((l, n))
        tab = {k: sum(l * n for l, n in v) / sum(n for _, n in v) for k, v in res.items()}
        best = min(tab, key=tab.get)
        log("goal-model validation 2017-18:", {k: round(v, 5) for k, v in tab.items()}, "->", best)
        kw = dict(half_life=best[0], ridge=best[1])
        json.dump(dict(best=kw, grid=[dict(half_life=k[0], ridge=k[1], loss=v) for k, v in tab.items()]),
                  open(D / "goal_tuning.json", "w"))
        jobs = [(g.drop(columns="country"), kw, "2012-07-01") for _, g in sorted(df.groupby("country"), key=lambda x: -len(x[1]))]
        parts = list(ex.map(_country, jobs))
    F = pd.concat([p[0] for p in parts]).sort_index()
    st = State(**kw)
    for _, s in parts:
        for a in ("teams", "lg", "fits", "fit_day", "hist", "h2h", "div_last"):
            getattr(st, a).update(getattr(s, a))
    st.last_date = max(s.last_date for _, s in parts)
    st._cache = {}
    df.drop(columns="country").to_parquet(D / "matches.parquet"); F.to_parquet(D / "features.parquet")
    joblib.dump(st, D / "state.joblib", compress=3)
    log("features", F.shape)


def usable(d, F):
    """Drop matches without a fitted goal model or with fewer than five earlier matches for either team."""
    keep = F[["dc_lh", "bayes_lh", "poisson_lh"]].notna().all(axis=1) & (F.n_h >= 5) & (F.n_a >= 5)
    return d[keep], F[keep]


def load():
    df, F = pd.read_parquet(D / "matches.parquet"), pd.read_parquet(D / "features.parquet")
    return usable(df.loc[F.index], F)


def targets(d):
    return (np.where(d.hg > d.ag, 0, np.where(d.hg == d.ag, 1, 2)), ((d.hg + d.ag) > 2.5).astype(int).values)


def stage_tune(trials=14):
    d, F = load(); X = design(F); y3, yo = targets(d)
    tr, va = (d.season <= TRAIN_END).values, d.season.isin(VALID).values

    def obj(t):
        p = dict(lr=t.suggest_float("lr", .02, .08, log=True), n=t.suggest_int("n", 120, 420, step=60),
                 leaves=t.suggest_int("leaves", 6, 32), min_child=t.suggest_int("min_child", 100, 800, log=True),
                 sub=t.suggest_float("sub", .6, 1.), col=t.suggest_float("col", .25, .8), l2=t.suggest_float("l2", 1, 60, log=True))
        return (logloss(Base("lgbm", "res", p).fit(X[tr], y3[tr]).predict(X[va]), y3[va])
                + logloss(Base("lgbm", "over", p).fit(X[tr], yo[tr]).predict(X[va]), yo[va]))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    s = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=3)); s.optimize(obj, trials)
    json.dump(dict(best=s.best_params, value=s.best_value, trials=[dict(value=t.value, **t.params) for t in s.trials]),
              open(D / "tree_tuning.json", "w"), indent=1)
    log("tree tuning", s.best_value, s.best_params)


def cats(d):
    c = d[["div", "home", "away"]].copy(); c["country"] = d["div"].map(country_of)
    return c


def stage_oos():
    """Season-by-season walk-forward: predictions for season S come from models trained on seasons < S only."""
    d, F = load(); X = design(F); y3, yo = targets(d); C = cats(d)
    tree = json.load(open(D / "tree_tuning.json"))["best"]
    out = {}
    for S in range(FIRST_OOS, max(TEST) + 1):
        tr, te = (d.season < S).values, (d.season == S).values
        for a in ALGOS:
            R = Base(a, "res", tree).fit(X[tr], y3[tr], C[tr]).predict(X[te], C[te])
            cols = {f"{a}_{k}": R[:, i] for i, k in enumerate("HDA")}
            if a != "elo":
                cols[f"{a}_O"] = Base(a, "over", tree).fit(X[tr], yo[tr], C[tr]).predict(X[te], C[te])
            out.setdefault(S, pd.DataFrame(index=d.index[te]))[list(cols)] = pd.DataFrame(cols, index=d.index[te])
        log("oos", S, int(tr.sum()), int(te.sum()))
    O = pd.concat(out.values())
    pd.concat([O, goal_probs(F.loc[O.index])], axis=1).to_parquet(D / "oos.parquet")


def goal_probs(F):
    g = {}
    for k in ("poisson", "dc", "bayes"):
        M = score_matrix(F[k + "_lh"], F[k + "_la"], 0. if k == "poisson" else F[k + "_rho"],
                         *((F.bayes_sh, F.bayes_sa) if k == "bayes" else (None, None)))
        p = m_1x2(M)
        g.update({f"{k}_H": p[:, 0], f"{k}_D": p[:, 1], f"{k}_A": p[:, 2], f"{k}_O": m_over(M, 2.5)})
    return pd.DataFrame(g, index=F.index)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, f in (("features", stage_features), ("tune", stage_tune), ("oos", stage_oos)):
        if what in (name, "all"):
            f()
