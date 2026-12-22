"""Drift detection, calibration monitoring and champion/challenger retraining."""
import json
import joblib
import numpy as np
import pandas as pd
from sqlalchemy import func, select
from . import evaluate as ev, production
from .config import settings
from .db import Fixture, Match, ModelVersion, Prediction, now
from .ensemble import ece, logloss
from .evaluate import block_ci

MIN_NEW, MIN_TEST = 1500, 300


def live_outcomes(s):
    """Latest pre-kick-off prediction per fixture joined to its result."""
    q = select(Prediction, Fixture, Match).join(Fixture, Prediction.fixture_id == Fixture.id).join(
        Match, (Match.home == Fixture.home) & (Match.away == Fixture.away) & (Match.div == Fixture.div)).where(Match.hg.isnot(None)).order_by(Prediction.id)
    out = {}
    for p, f, m in s.execute(q):
        if abs((m.date - f.kickoff.date()).days) <= 1 and p.payload.get("sufficient"):
            pr = p.payload["probs"]
            out[f.id] = dict(date=m.date, div=m.div, h=pr["H"], d=pr["D"], a=pr["A"], y=0 if m.hg > m.ag else 1 if m.hg == m.ag else 2, version=p.model_version)
    return pd.DataFrame(out.values())


def drift(P, y):
    """Is realised log loss consistent with what the model itself expects? z > 3 signals drift."""
    P, y = np.asarray(P, float), np.asarray(y)
    lp = -np.log(np.clip(P, 1e-6, 1)); mean = (P * lp).sum(1); var = (P * lp ** 2).sum(1) - mean ** 2
    got = lp[np.arange(len(y)), y]
    return dict(n=len(y), logloss=float(got.mean()), expected=float(mean.mean()), z=float((got - mean).sum() / np.sqrt(var.sum())))


def daily_monitor(s):
    d = live_outcomes(s)
    if len(d) < 30:
        return dict(status="collecting", settled_predictions=len(d), needed=30)
    P = d[["h", "d", "a"]].values; r = drift(P, d.y.values)
    r.update(status="drift" if abs(r["z"]) > 3 else "stable", home_calibration_error=ece(d.h, d.y == 0, 5))
    return r


def history_features(s):
    """Rebuild leak-free features for the whole history from the live database, so new results are included."""
    from .clean import COLS
    from .config import country_of
    from .features import State, run
    from .train import usable
    cols = [getattr(Match, c) for c in COLS + ["season"]]
    df = pd.DataFrame(s.execute(select(*cols).where(Match.hg.isnot(None)).order_by(Match.date, Match.div, Match.home)).all(), columns=COLS + ["season"])
    df["date"] = pd.to_datetime(df.date)
    num = [c for c in COLS if c not in ("div", "date", "time", "home", "away")]
    df[num] = df[num].astype(float)
    kw = json.load(open(settings.artifacts_dir / "goal_tuning.json"))["best"]
    F = pd.concat([run(g, State(**kw))[0] for _, g in df.groupby(df["div"].map(country_of))]).sort_index()
    return usable(df.loc[F.index], F)


def challenge(s, engine):
    """Train a challenger and promote it only if it beats production on matches neither model has seen."""
    prod = engine.bundle; cut = pd.Timestamp(prod["trained_to"])
    n = s.scalar(select(func.count(Match.id)).where(Match.date > cut.date(), Match.hg.isnot(None)))
    if n < MIN_NEW:
        return dict(action="kept", reason=f"{n} new matches since the last training; {MIN_NEW} are needed")
    d, F = history_features(s); new = d[d.date > cut]
    hold = new.date.quantile(1 - max(MIN_TEST, len(new) // 3) / len(new)); te = (d.date > hold).values
    ch = dict(prod, version="v" + now().strftime("%Y%m%d-%H%M"), trained_to=str(hold.date()), n_train=int((~te).sum()), bases=production.fit_bases(d[~te], F[~te]))
    y = np.where(d.hg > d.ag, 0, np.where(d.hg == d.ag, 1, 2))[te]; P = {}
    for k, b in (("production", prod), ("challenger", ch)):
        O = production.base_predict(b["bases"], F[te], production.cats(d[te])); P[k] = ev.apply_pools(b["pools"], O, d[te])[0]
    l = {k: -np.log(np.clip(p[np.arange(len(y)), y], 1e-6, 1)) for k, p in P.items()}
    ci = block_ci(d.date[te], l["challenger"] - l["production"])
    met = dict(n=len(y), production=logloss(P["production"], y), challenger=logloss(P["challenger"], y), diff_ci=ci)
    promote = ci[1] is not None and ci[1] < 0
    path = f"model-{ch['version']}.joblib"; joblib.dump(ch, settings.artifacts_dir / path, compress=3)
    register(s, ch["version"], path, met, "production" if promote else "challenger")
    if promote:
        engine._b = ch
    return dict(action="promoted" if promote else "kept", **met)


def register(s, version, path, metrics, role):
    if role == "production":
        for m in s.scalars(select(ModelVersion).where(ModelVersion.role == "production")):
            m.role = "retired"
    s.merge(ModelVersion(version=version, path=path, metrics=json.loads(json.dumps(metrics, default=str)), role=role, created_at=now())); s.commit()


def rollback(s, engine, version):
    m = s.get(ModelVersion, version)
    if m is None or not (settings.artifacts_dir / m.path).exists():
        raise ValueError("Unknown model version")
    b = production.load_bundle(settings.artifacts_dir / m.path)
    for x in s.scalars(select(ModelVersion).where(ModelVersion.role == "production")):
        x.role = "retired"
    m.role = "production"; s.commit(); engine._b = b
    return dict(production=version)
