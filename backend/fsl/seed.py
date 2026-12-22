"""python -m fsl.seed - create/upgrade the schema and load history, test predictions and the production model once."""
import json
import httpx
import numpy as np
import pandas as pd
from alembic import command
from alembic.config import Config
from sqlalchemy import func, insert, select
from .clean import COLS, load_history
from .config import ROOT, settings
from .db import Match, ModelVersion, Session, TestPrediction, engine, now
from .monitor import register
from .train import log


def migrate(url=None):
    c = Config(str(ROOT / "alembic.ini"))
    if url: c.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    command.upgrade(c, "head")


def ensure_history():
    p = settings.data_dir / "Matches.csv"; p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        log("downloading history"); tmp = p.with_suffix(".part")
        with httpx.stream("GET", settings.history_url, timeout=120, follow_redirects=True) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for c in r.iter_bytes(): f.write(c)
        tmp.rename(p)
    return p


def none(df):
    return df.astype(object).where(df.notna(), None)


def seed():
    migrate()
    with Session() as s:
        if not s.scalar(select(func.count(Match.id))):
            df, _ = load_history(ensure_history()); t = now()
            q = .5 + .1 * df[["hthg", "hst", "o_h", "o_o25", "o_ahh"]].notna().sum(axis=1)
            df = df[COLS + ["season"]].assign(quality=q.round(2), source="football-data.co.uk (xgabora mirror)", retrieved_at=t)
            df["date"] = df.date.dt.date; rec = none(df).to_dict("records")
            for i in range(0, len(rec), 5000):
                s.execute(insert(Match), rec[i:i + 5000])
            s.commit(); log("matches", len(rec))
        tp = settings.artifacts_dir / "test_predictions.parquet"
        if tp.exists() and not s.scalar(select(func.count(TestPrediction.match_id))):
            p = pd.read_parquet(tp); lo = p.date.min().date()
            ids = {(m.date, m.home, m.away): m.id for m in s.execute(select(Match.id, Match.date, Match.home, Match.away).where(Match.date >= lo))}
            mod = [c for c in p.columns if c.startswith("m_")]; rec = []
            for r in p.to_dict("records"):
                i = ids.get((r["date"].date(), r["home"], r["away"]))
                if i:
                    rec.append(dict(match_id=i, **{k: float(r[k]) for k in ("p_h", "p_d", "p_a", "p_over", "lh", "la", "rho")},
                                    models={c[2:]: None if r[c] != r[c] else round(float(r[c]), 4) for c in mod}))
            for i in range(0, len(rec), 5000):
                s.execute(insert(TestPrediction), rec[i:i + 5000])
            s.commit(); log("test predictions", len(rec))
        if not s.scalar(select(func.count(ModelVersion.version))):
            f = sorted(settings.artifacts_dir.glob("model-*.joblib"))
            if f:
                rep = json.load(open(settings.artifacts_dir / "report.json")); e = [m for m in rep["models"]["result"] if m["model"] == "ensemble"][0]
                register(s, f[-1].stem[6:], f[-1].name, dict(test=e, trained_to=rep["totals"]["test_to"]), "production")
    log("ready")


if __name__ == "__main__":
    seed()
