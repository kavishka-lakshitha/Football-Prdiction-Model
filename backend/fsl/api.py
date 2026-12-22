"""HTTP API. Interactive documentation is served at /docs."""
import json
import secrets
from contextlib import asynccontextmanager
from datetime import date, timedelta
from functools import lru_cache
import numpy as np
import pandas as pd
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import func, or_, select
from . import monitor, production
from .clean import kickoff_utc
from .config import LEAGUES, settings
from .db import (Fixture, JobRun, Match, ModelVersion, Prediction, Session, Setting, SlipEvent, SlipRow, SourceStatus, TestPrediction, now,
                 verify_chain)
from .engine import Engine, assess, get_settings, jsonable
from .market import label
from .names import resolve

eng = Engine()


def refresh_and_slip(s):
    out = dict(results=eng.update_results(s), settled=eng.settle(s), fixtures=eng.update_fixtures(s), context=eng.update_context(s))
    return {**out, "slip": eng.daily_slip(s)}


def recheck(s):
    return dict(fixtures=eng.update_fixtures(s), context=eng.update_context(s, 3), recheck=eng.recheck(s))


JOBS = {"daily": refresh_and_slip, "results": eng.update_results, "fixtures": eng.update_fixtures, "recheck": recheck, "settle": eng.settle,
        "monitor": monitor.daily_monitor, "slip": eng.daily_slip, "retrain": lambda s: monitor.challenge(s, eng)}
SCHEDULE = {"daily": dict(hour=12, minute=5), "recheck": dict(minute="*/30"), "settle": dict(hour=9, minute=10), "results": dict(hour=8, minute=40),
            "monitor": dict(hour=9, minute=20), "retrain": dict(day_of_week="mon", hour=4, minute=15)}


def make_scheduler():
    sch = BackgroundScheduler(timezone=settings.timezone)
    for k, v in SCHEDULE.items():
        sch.add_job(eng.job, CronTrigger(timezone=settings.timezone, **v), args=[k, JOBS[k]], id=k, coalesce=True, max_instances=1, misfire_grace_time=3600)
    return sch


@asynccontextmanager
async def life(app):
    sch = make_scheduler() if settings.enable_scheduler else None
    if sch: sch.start()
    yield
    if sch: sch.shutdown(wait=False)


app = FastAPI(title="Football Slip Lab API", version="1.0.0", lifespan=life,
              description="Predictions are statistical estimates, never guarantees. The system does not place bets.")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins.split(","), allow_methods=["*"], allow_headers=["*"])


def db():
    with Session() as s:
        yield s


def admin(x_admin_token: str = Header("")):
    if settings.admin_token and not secrets.compare_digest(x_admin_token, settings.admin_token):
        raise HTTPException(401, "Admin token required")


@lru_cache
def report():
    p = settings.artifacts_dir / "report.json"
    if not p.exists(): raise HTTPException(503, "No evaluation report. Run python -m fsl.evaluate")
    return json.load(open(p))


@lru_cache
def slips_bt():
    x = pd.read_parquet(settings.artifacts_dir / "backtest_slips.parquet"); return x.to_dict("records")


def slip_json(s, r):
    ev = s.scalars(select(SlipEvent).where(SlipEvent.slip_id == r.id).order_by(SlipEvent.id)).all()
    return dict(id=r.id, created_at=r.created_at.isoformat(), slip_date=str(r.slip_date), status=r.status, model_version=r.model_version, hash=r.hash,
                events=[dict(kind=e.kind, at=e.at.isoformat(), **e.payload) for e in ev], **r.payload)


@app.get("/api/health")
def health(s=Depends(db)):
    return dict(ok=True, matches=s.scalar(select(func.count(Match.id))), time=now().isoformat())


@app.get("/api/slip/today")
def today(s=Depends(db)):
    r = s.scalar(select(SlipRow).order_by(SlipRow.id.desc()).limit(1)); loc = now().astimezone(settings.tz).date()
    o = report()["slip"]["overall"]
    hist = dict(win_rate=o["win_rate"], n=o["slips"], ci=o["block_ci"], source="walk-forward test, unseen data")
    if r is None or r.slip_date != loc:
        return dict(status=None, date=str(loc), message="No slip has been generated today.", history=hist, latest=slip_json(s, r) if r else None)
    return dict(**slip_json(s, r), history=hist)


@app.get("/api/dashboard")
def dashboard(s=Depends(db)):
    r = report(); t = today(s); m = s.scalar(select(ModelVersion).where(ModelVersion.role == "production").order_by(ModelVersion.created_at.desc()))
    bt = [x for x in slips_bt() if x["legs"]]; last = pd.Timestamp(bt[-1]["day"])

    def rec(n):
        z = [x for x in bt if pd.Timestamp(x["day"]) > last - pd.Timedelta(days=n)]
        return dict(slips=len(z), won=sum(x["won"] for x in z), roi=float(np.mean([x["odds"] * x["won"] - 1 for x in z])), to=str(last.date()), source="backtest")
    live = [e.payload for e in s.scalars(select(SlipEvent).where(SlipEvent.kind == "settled"))]
    mon = s.scalar(select(JobRun).where(JobRun.job == "monitor", JobRun.ok.is_(True)).order_by(JobRun.id.desc()))
    job = s.scalar(select(JobRun).order_by(JobRun.id.desc()))
    return dict(slip=t, overall=r["slip"]["overall"], strict=r["slip"]["strict"], last30=rec(30), last90=rec(90), live=dict(settled=len(live), won=sum(p["result"] == "won" for p in live)),
                model=dict(version=m.version if m else None, created_at=m.created_at.isoformat() if m else None, status=(mon.detail or {}).get("status") if mon else "no live data yet"),
                data=dict(matches=s.scalar(select(func.count(Match.id))), latest_result=str(s.scalar(select(func.max(Match.date)))),
                          quality=float(s.scalar(select(func.avg(Match.quality)).where(Match.season >= r["split"]["test"][0])) or 0)),
                last_job=dict(job=job.job, ok=job.ok, at=job.started.isoformat()) if job else None, odds_bands=r["odds_bands"], totals=r["totals"])


@app.get("/api/slips")
def slips(s=Depends(db), limit: int = Query(100, le=500)):
    return dict(chain=verify_chain(s), items=[slip_json(s, r) for r in s.scalars(select(SlipRow).order_by(SlipRow.id.desc()).limit(limit))])


@app.get("/api/leagues")
def leagues():
    return [dict(div=k, country=c, league=l) for k, (c, l) in LEAGUES.items()]


@app.get("/api/teams")
def teams(div: str, s=Depends(db)):
    last = s.scalar(select(func.max(Match.season)).where(Match.div == div))
    return sorted(t for (t,) in s.execute(select(Match.home).where(Match.div == div, Match.season == last).distinct()))


@app.get("/api/matches")
def matches(s=Depends(db), div: str = "", q: str = "", season: int | None = None, predicted: bool = False, page: int = Query(1, ge=1), size: int = Query(25, ge=1, le=100)):
    st = select(Match, TestPrediction).join(TestPrediction, TestPrediction.match_id == Match.id, isouter=not predicted)
    if div: st = st.where(Match.div == div)
    if season: st = st.where(Match.season == season)
    if q: st = st.where(or_(Match.home.ilike(f"%{q}%"), Match.away.ilike(f"%{q}%")))
    n = s.scalar(select(func.count()).select_from(st.with_only_columns(Match.id).subquery()))
    return dict(total=n, page=page, size=size, items=[match_json(m, p) for m, p in s.execute(st.order_by(Match.date.desc(), Match.id).offset((page - 1) * size).limit(size))])


def match_json(m, p=None):
    d = {c: getattr(m, c) for c in ("id", "div", "season", "home", "away", "hg", "ag", "hthg", "htag", "hs", "as_", "hst", "ast", "hc", "ac", "o_h", "o_d", "o_a", "o_o25", "o_u25", "ah", "o_ahh", "o_aha", "source", "quality")}
    d.update(date=str(m.date), country=LEAGUES[m.div][0], league=LEAGUES[m.div][1], retrieved_at=m.retrieved_at.isoformat())
    df = pd.DataFrame([dict(date=pd.Timestamp(m.date), time=m.time)])
    d["kickoff_local"] = kickoff_utc(df)[0].tz_convert(settings.timezone).strftime("%Y-%m-%d %H:%M") if m.time else None
    if p: d["prediction"] = dict(H=p.p_h, D=p.p_d, A=p.p_a, over25=p.p_over, xg_home=p.lh, xg_away=p.la, rho=p.rho, models=p.models, kind="walk-forward test prediction")
    return d


@app.get("/api/matches/{mid}")
def match(mid: int, s=Depends(db)):
    m = s.get(Match, mid)
    if m is None: raise HTTPException(404, "Match not found")
    return match_json(m, s.get(TestPrediction, mid))


@app.get("/api/fixtures")
def fixtures(s=Depends(db), hours: int = Query(24, ge=1, le=240)):
    out = []
    for f in eng.window(s, hours):
        p = s.scalar(select(Prediction).where(Prediction.fixture_id == f.id).order_by(Prediction.id.desc()).limit(1))
        out.append(dict(id=f.id, div=f.div, country=LEAGUES[f.div][0], league=LEAGUES[f.div][1], home=f.home, away=f.away, kickoff=f.kickoff.isoformat(), source=f.source,
                        status=f.status, prediction=p.payload if p else None))
    return out


class AnalyseIn(BaseModel):
    div: str; home: str = Field(min_length=2, max_length=80); away: str = Field(min_length=2, max_length=80)
    odds_home: float | None = Field(None, gt=1, le=1000); odds_draw: float | None = Field(None, gt=1, le=1000); odds_away: float | None = Field(None, gt=1, le=1000)
    odds_over25: float | None = Field(None, gt=1, le=1000); odds_under25: float | None = Field(None, gt=1, le=1000)


@app.post("/api/analyse")
def analyse(b: AnalyseIn, s=Depends(db)):
    if b.div not in LEAGUES: raise HTTPException(422, "Unknown league")
    pool = {t for (c, t) in eng.state.teams if c == LEAGUES[b.div][0]}
    h, a = resolve(b.home, pool), resolve(b.away, pool)
    if h is None or a is None or h == a:
        bad = " and ".join(x for x, y in ((b.home, h), (b.away, a)) if y is None) or "Both names match the same team"
        return dict(sufficient=False, reason=f"Not found in the {LEAGUES[b.div][0]} history: {bad}" if h is None or a is None else bad)
    pr = {k: v for k, v in {("H", None): b.odds_home, ("D", None): b.odds_draw, ("A", None): b.odds_away, ("O", 2.5): b.odds_over25, ("U", 2.5): b.odds_under25}.items() if v}
    day = now().astimezone(settings.tz).date(); st = eng.state
    r = production.predict(eng.bundle, st, [dict(div=b.div, home=h, away=a, date=day, prices=pr)])[0]
    last = st.div_last.get(b.div)
    r.update(div=b.div, country=LEAGUES[b.div][0], league=LEAGUES[b.div][1], home=h, away=a, history_age_days=(day - last.date()).days if last is not None else None,
             odds_observed_at=now().isoformat() if pr else None, context={}, h2h=list(st.h2h.get(tuple(sorted((h, a))), []))[::-1])
    r["risk"] = assess(r, get_settings(s))
    if r["sufficient"]:
        r["form"] = {k: [dict(date=str(x["date"].date()), gf=x["gf"], ga=x["ga"], pts=x["pts"]) for x in list(st.teams[(r["country"], t)].all)[-10:]] for k, t in (("home", h), ("away", a))}
        ok = [m for m in r["markets"] if m["odds"] and m["single_outcome"] and m["price_validated"]]
        best = max(ok, key=lambda m: m["ev"], default=None); r["best_market"] = best
        if r["risk"]["reject"]: r["decision"] = dict(status="NOT QUALIFIED", reason="; ".join(r["risk"]["reject"]))
        elif best is None: r["decision"] = dict(status="NOT QUALIFIED", reason="Enter bookmaker prices to compare markets")
        elif best["p_low"] * best["odds"] <= 1: r["decision"] = dict(status="NOT QUALIFIED", reason=f"No market is priced above its conservative fair value (best: {best['label']}, expected value {best['ev']:+.1%})")
        else: r["decision"] = dict(status="VALUE FLAG", reason=f"{best['label']} is priced above the conservative estimate. In testing, selections flagged this way lost {abs(report()['value_check']['roi']):.1%} per unit staked, so treat this as a disagreement with the bookmaker, not a tip" if report()["value_check"]["roi"] < 0 else f"{best['label']} is priced above the conservative estimate")
    return jsonable(r)


@app.get("/api/backtest")
def backtest():
    return report()


@app.get("/api/backtest/slips")
def backtest_slips(year: int | None = None, legs: int | None = None, result: str = "", page: int = Query(1, ge=1), size: int = Query(25, ge=1, le=200)):
    z = [x for x in slips_bt()[::-1] if (not year or x["day"].startswith(str(year))) and (not legs or x["legs"] == legs)
         and (not result or (result == "no_bet" and not x["legs"]) or (x["legs"] and x["won"] == (result == "won") and result != "no_bet"))]
    return dict(total=len(z), page=page, items=[{**x, "selections": json.loads(x["selections"])} for x in z[(page - 1) * size:page * size]])


@app.get("/api/backtest/equity")
def equity():
    e, o = 0., []
    for x in slips_bt():
        if x["legs"]:
            e += x["odds"] - 1 if x["won"] else -1.; o.append(dict(day=x["day"], equity=round(e, 3), won=x["won"], odds=round(x["odds"], 3), p=round(x["p"], 4)))
    return o


@app.get("/api/models")
def models(s=Depends(db)):
    r = report()
    return dict(comparison=r["models"], weights=r["weights"], devig=r["devig"], calibration=r["calibration"], league_weights=r["league_weights"], tuning=json.load(open(settings.artifacts_dir / "goal_tuning.json")),
                versions=[dict(version=m.version, role=m.role, created_at=m.created_at.isoformat(), metrics=m.metrics) for m in s.scalars(select(ModelVersion).order_by(ModelVersion.created_at.desc()))])


@app.post("/api/models/{version}/activate", dependencies=[Depends(admin)])
def activate(version: str, s=Depends(db)):
    try: return monitor.rollback(s, eng, version)
    except ValueError as e: raise HTTPException(404, str(e))


@app.get("/api/sources")
def sources(s=Depends(db)):
    have = {r.name: r for r in s.scalars(select(SourceStatus))}
    role = {"football-data.co.uk": "Results, upcoming fixtures and Bet365 reference odds (free)", "the-odds-api": "Live odds including 1xBet", "api-football": "Injuries, lineups, match status", "football-data.org": "Backup fixture list"}
    out = [dict(name="Historical archive (xgabora mirror)", role="Results, match statistics and Bet365/market-best odds since 2000", configured=True, last_success=None, last_error=None, rows=s.scalar(select(func.count(Match.id))))]
    for p in eng.p.values():
        r = have.get(p.name)
        out.append(dict(name=p.name, role=role[p.name], configured=p.configured, last_success=r.last_success.isoformat() if r and r.last_success else None, last_attempt=r.last_attempt.isoformat() if r and r.last_attempt else None,
                        last_error=r.last_error if r else None if p.configured else "Awaiting API key", rows=r.rows if r else None))
    cov = s.execute(select(Match.div, func.count(Match.id), func.min(Match.date), func.max(Match.date), func.avg(Match.quality)).group_by(Match.div)).all()
    return dict(sources=out, coverage=[dict(div=d, country=LEAGUES[d][0], league=LEAGUES[d][1], matches=n, first=str(a), last=str(b), quality=float(q)) for d, n, a, b, q in cov],
                jobs=[dict(id=j.id, job=j.job, ok=j.ok, started=j.started.isoformat(), detail=j.detail) for j in s.scalars(select(JobRun).order_by(JobRun.id.desc()).limit(15))])


class SlipSettings(BaseModel):
    min_odds: float = Field(1.95, ge=1.01, le=100); max_odds: float = Field(2.0, ge=1.01, le=100); target_prob: float = Field(.75, ge=.05, le=.99)
    max_sigma: float = Field(.025, ge=.01, le=.5); exclude_lower: bool = True; min_team_matches: int = Field(10, ge=5, le=200); max_odds_age_hours: float = Field(78, ge=.1, le=240)
    max_history_age_days: int = Field(21, ge=1, le=120); equivalence_tol: float = Field(.005, ge=0, le=.05)

    @model_validator(mode="after")
    def order(self):
        if self.min_odds > self.max_odds: raise ValueError("Minimum odds must not exceed maximum odds")
        return self


@app.get("/api/settings")
def read_settings(s=Depends(db)):
    return dict(slip=get_settings(s), schedule=SCHEDULE, timezone=settings.timezone, scheduler=settings.enable_scheduler, admin_required=bool(settings.admin_token),
                keys={p.name: bool(p.key) for p in eng.p.values() if p.needs_key})


@app.put("/api/settings", dependencies=[Depends(admin)])
def write_settings(b: SlipSettings, s=Depends(db)):
    s.merge(Setting(key="slip", value=b.model_dump())); s.commit()
    return get_settings(s)


@app.post("/api/jobs/{name}", dependencies=[Depends(admin)])
def run_job(name: str):
    if name not in JOBS: raise HTTPException(404, "Unknown job")
    return eng.job(name, JOBS[name])
