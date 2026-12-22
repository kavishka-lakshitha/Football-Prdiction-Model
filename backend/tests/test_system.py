"""Database, scheduler, API and the complete daily workflow. Fixture feeds here are synthetic: they test software, not accuracy."""
import json
from datetime import timedelta
import httpx
import joblib
import pandas as pd
import pytest
from sqlalchemy import func, select, text
from fsl.db import Match, Odds, Setting, SlipEvent, SlipRow, append_slip, engine, now, verify_chain
from fsl.engine import INSUFFICIENT, NO_BET, NOT_ACHIEVED, QUALIFIED, WAIT, Engine
from fsl.providers.sources import ApiFootball, FootballDataCoUk, FootballDataOrg, TheOddsApi
from fsl.production import load_bundle

E0 = ["Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton", "Chelsea", "Crystal Palace", "Everton", "Fulham", "Liverpool", "Man City", "Man United"]
FEED = {}


def handler(r):
    u = r.url
    if FEED.get("down"): raise httpx.ConnectError("down")
    if u.host.endswith("football-data.co.uk"):
        if u.path == "/fixtures.csv": return httpx.Response(200, text=FEED["fixtures"])
        return httpx.Response(200, text=FEED["results"]) if u.path.endswith("/E0.csv") else httpx.Response(404)
    if "the-odds-api" in u.host:
        return httpx.Response(200, json=[{"key": "soccer_epl", "active": True}] if u.path == "/v4/sports" else FEED.get("odds", []))
    if "api-sports" in u.host:
        k = u.path.strip("/"); return httpx.Response(200, json=dict(errors=[], response=FEED.get(k, [])))
    return httpx.Response(403)


def feed(price=1.97, hours=5):
    t = pd.Timestamp(now()).tz_convert("Europe/London")
    res = ["Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,HS,AS,HST,AST,B365H,B365D,B365A"]
    for w in range(1, 7):
        d = (t - pd.Timedelta(days=3 * w)).strftime("%d/%m/%Y")
        res += [f"E0,{d},15:00,{E0[i]},{E0[(i + w) % 6 + 6]},{(i + w) % 3},{i % 2},0,0,12,10,5,4,2.1,3.4,3.5" for i in range(6)]
    ko = t + pd.Timedelta(hours=hours)
    fx = ["Div,Date,Time,HomeTeam,AwayTeam,B365H,B365D,B365A,B365>2.5,B365<2.5"] + [f"E0,{ko:%d/%m/%Y},{ko:%H:%M},{E0[i]},{E0[i + 6]},{price if i == 0 else 2.6},3.5,3.9,1.7,2.2" for i in range(6)]
    FEED.clear(); FEED.update(results="\n".join(res), fixtures="\n".join(fx)); return ko


@pytest.fixture(scope="module")
def eng(artifacts):
    t = httpx.MockTransport(handler); mk = lambda c, k="": c(k, transport=t, backoff=0)
    e = Engine(dict(couk=mk(FootballDataCoUk), odds=mk(TheOddsApi), apif=mk(ApiFootball, "k"), fdo=mk(FootballDataOrg)), load_bundle(), joblib.load(artifacts / "state.joblib"))
    from fsl.db import Session
    with Session() as s:      # team names already known to the database; wide price-age limit so tests pass on any weekday
        s.merge(Setting(key="slip", value={"max_odds_age_hours": 240}))
        for i in range(0, 12, 2):
            s.add(Match(div="E0", date=pd.Timestamp("2026-05-01").date(), season=2025, home=E0[i], away=E0[i + 1], hg=1, ag=1, source="test", retrieved_at=now(), quality=1.))
            s.add(Match(div="E0", date=pd.Timestamp("2026-05-02").date(), season=2025, home=E0[i + 1], away=E0[i], hg=1, ag=1, source="test", retrieved_at=now(), quality=1.))
        s.commit()
    return e


def last(s): s.expire_all(); return s.scalar(select(SlipRow).order_by(SlipRow.id.desc()).limit(1))


def test_1_outage_gives_insufficient_data(eng, s):
    feed(); FEED["down"] = True
    assert eng.job("fixtures", eng.update_fixtures)["ok"]; r = eng.job("slip", eng.daily_slip)
    assert r["detail"]["status"] == INSUFFICIENT and last(s).payload["selections"] == []


def test_2_results_load_once(eng, s):
    feed(); a = eng.update_results(s); b = eng.update_results(s)
    assert a["added"] == 36 and b["added"] == 0
    assert eng.state.div_last["E0"].date() == s.scalar(select(func.max(Match.date)))


def test_3_full_day_reports_target_not_achieved(eng, s):
    feed(); r = eng.update_fixtures(s); assert r["matched"] == 6
    n = s.scalar(select(func.count(Odds.id))); eng.update_fixtures(s)
    out = eng.daily_slip(s); p = last(s).payload; m = p["summary"]
    assert out["status"] == NOT_ACHIEVED and p["matches_analysed"] == 6 and 1.95 <= m["odds"] <= 2.0 and m["prob"] < .75 and m["interval"][0] < m["prob"] < m["interval"][1]
    prod = 1
    for x in p["selections"]: prod *= x["odds"]
    assert prod == pytest.approx(m["odds"]) and all(x["evidence"] and x["failure"] and x["kickoff_local"] for x in p["selections"]) and "verify on 1xBet" in p["bookmaker"] and n > 0


def test_3b_stale_price_is_rejected(eng, s, monkeypatch):
    import fsl.engine as E
    monkeypatch.setattr(E, "get_settings", lambda s: {**E.SLIP_DEFAULTS, "max_odds_age_hours": 0})
    assert eng.daily_slip(s)["status"] == INSUFFICIENT and last(s).payload["rejections"] == {"Bookmaker price is too old": 6}


def test_4_status_flow_wait_then_qualified_then_invalidated(eng, s, monkeypatch):
    import fsl.engine as E
    monkeypatch.setattr(E, "get_settings", lambda s: {**E.SLIP_DEFAULTS, "max_odds_age_hours": 240, "target_prob": .30})
    ko = feed(); eng.update_fixtures(s); assert eng.daily_slip(s)["status"] == WAIT
    L = [dict(fixture=dict(id=100 + i, date=ko.tz_convert("UTC").isoformat(), status=dict(short="NS"), venue=dict(name="V")), league=dict(id=39), teams=dict(home=dict(name=E0[i]), away=dict(name=E0[i + 6])), goals=dict(home=None, away=None)) for i in range(6)]
    FEED.update({"fixtures/lineups": [dict(team=dict(name=x), formation="4-3-3", startXI=[]) for x in "AB"], "injuries": [dict(team=dict(name="A"), player=dict(name="P", type="Missing", reason="Knee"))]})
    csv = FEED["fixtures"]; real = handler

    def h(r): return httpx.Response(200, json=dict(errors=[], response=L)) if r.url.path == "/fixtures" else real(r)
    eng.p["apif"].http = httpx.Client(base_url=ApiFootball.base, transport=httpx.MockTransport(h))
    eng.update_fixtures(s); assert eng.update_context(s)["checked"] == 6
    assert eng.daily_slip(s)["status"] == QUALIFIED and eng.recheck(s)["invalidated"] is False
    sl = last(s); before = json.dumps(sl.payload, sort_keys=True)
    for x in sl.payload["selections"]:
        for mk in "HDA":
            s.add(Odds(fixture_id=x["fixture_id"], bookmaker="bet365", market=mk, line=None, price=1.5, observed_at=now() + timedelta(hours=2), source="test"))
        s.add(Odds(fixture_id=x["fixture_id"], bookmaker="bet365", market="O", line=2.5, price=1.2, observed_at=now() + timedelta(hours=2), source="test"))
        s.add(Odds(fixture_id=x["fixture_id"], bookmaker="bet365", market="U", line=2.5, price=4., observed_at=now() + timedelta(hours=2), source="test"))
    s.commit(); r = eng.recheck(s)
    assert r["invalidated"] and json.dumps(last(s).payload, sort_keys=True) == before


def test_5_settlement(eng, s):
    sl = last(s)
    for x in sl.payload["selections"]:
        s.add(Match(div=x["div"], date=pd.Timestamp(x["kickoff"]).date(), season=2026, home=x["home"], away=x["away"], hg=3, ag=0, source="test", retrieved_at=now(), quality=1.))
    s.commit(); assert eng.settle(s)["settled"] >= 1 and eng.settle(s)["settled"] == 0
    e = s.scalar(select(SlipEvent).where(SlipEvent.slip_id == sl.id, SlipEvent.kind == "settled")); assert e.payload["result"] in ("won", "lost", "partial")


def test_6_no_combination(eng, s, monkeypatch):
    import fsl.engine as E
    monkeypatch.setattr(E, "get_settings", lambda s: {**E.SLIP_DEFAULTS, "max_odds_age_hours": 240, "min_odds": 1.011, "max_odds": 1.012})
    assert eng.daily_slip(s)["status"] in (NO_BET, INSUFFICIENT)


def test_7_1xbet_price_is_preferred(eng, s):
    f = eng.window(s)[0]; assert eng.prices(s, f.id)[0] == "bet365"
    s.add(Odds(fixture_id=f.id, bookmaker="onexbet", market="H", line=None, price=2.22, observed_at=now(), source="the-odds-api")); s.commit()
    b, _, d = eng.prices(s, f.id); assert b == "onexbet" and d == {("H", None): 2.22}


@pytest.mark.parametrize("q", ["UPDATE slips SET status='QUALIFIED'", "DELETE FROM slips", "UPDATE predictions SET model_version='x'", "DELETE FROM slip_events"])
def test_history_is_append_only(eng, s, q):
    with pytest.raises(Exception, match="append-only"):
        with engine.begin() as c: c.execute(text(q))


def test_hash_chain_detects_tampering(eng, s):
    append_slip(s, now().date(), NO_BET, "t", dict(selections=[])); assert verify_chain(s)["valid"]
    i = last(s).id
    drop, make = (["DROP TRIGGER slips_no_update"], None) if engine.dialect.name == "sqlite" else (["ALTER TABLE slips DISABLE TRIGGER USER"], ["ALTER TABLE slips ENABLE TRIGGER USER"])
    with engine.begin() as c:
        for x in drop: c.execute(text(x))
        c.execute(text(f"UPDATE slips SET status='{QUALIFIED}' WHERE id={i}"))
    s.expire_all(); assert verify_chain(s) == dict(valid=False, broken_at=i, checked=verify_chain(s)["checked"])
    with engine.begin() as c:
        c.execute(text(f"UPDATE slips SET status='{NO_BET}' WHERE id={i}"))
        for x in make or ["CREATE TRIGGER slips_no_update BEFORE UPDATE ON slips BEGIN SELECT RAISE(ABORT, 'slips is append-only'); END"]: c.execute(text(x))


def test_unique_match_constraint(eng, s):
    m = s.scalar(select(Match).limit(1)); s.add(Match(div=m.div, date=m.date, season=1, home=m.home, away=m.away, source="x", retrieved_at=now(), quality=1.))
    with pytest.raises(Exception): s.commit()
    s.rollback()


def test_times_keep_their_zone(eng, s, api):
    from fsl.db import Fixture
    s.expire_all(); assert last(s).created_at.utcoffset() == timedelta(0)
    assert all(x["created_at"].endswith("+00:00") for x in api.get("/api/slips").json()["items"])
    f = s.scalar(select(Fixture).limit(1)); assert f.kickoff.tzinfo and api.get("/api/dashboard").json()["last_job"]["at"].endswith("+00:00")


def test_failed_job_is_recorded(eng):
    r = eng.job("boom", lambda s: 1 / 0); assert r["ok"] is False and "ZeroDivisionError" in r["detail"]["error"]


def test_scheduler_times():
    from fsl.api import make_scheduler
    sch = make_scheduler(); sch.start(paused=True); j = {x.id: x for x in sch.get_jobs()}
    n = j["daily"].next_run_time; assert (n.hour, n.minute) == (12, 5) and n.utcoffset() == timedelta(hours=5, minutes=30) and len(j) == 6; sch.shutdown()


def test_drift_detector():
    import numpy as np
    from fsl.monitor import drift
    r = np.random.default_rng(0); P = r.dirichlet([4, 3, 3], 4000); y = np.array([r.choice(3, p=q) for q in P])
    assert abs(drift(P, y)["z"]) < 3 and drift(P, P.argmin(1))["z"] > 3


@pytest.fixture(scope="module")
def api(eng):
    from fastapi.testclient import TestClient
    import fsl.api as A
    A.eng._b, A.eng._s, A.eng._synced = eng._b, eng._s, True
    return TestClient(A.app)


@pytest.mark.parametrize("p", ["health", "dashboard", "slip/today", "slips", "leagues", "teams?div=E0", "matches?q=Arsenal", "fixtures", "backtest", "backtest/slips?result=won", "backtest/equity", "models", "sources", "settings"])
def test_api_reads(api, p): assert api.get(f"/api/{p}").status_code == 200


def test_api_analyse(api):
    r = api.post("/api/analyse", json=dict(div="E0", home="Manchester City", away="Arsenal", odds_home=2.1, odds_draw=3.5, odds_away=3.4)).json()
    assert r["sufficient"] and abs(sum(r["probs"][k] for k in "HDA") - 1) < 1e-6 and r["monte_carlo"]["n"] == 100_000 and r["decision"]["status"]
    m = {x["market"]: x for x in r["markets"] if x["line"] is None}; assert abs(m["1X"]["p_model"] - r["probs"]["H"] - r["probs"]["D"]) < 1e-6
    assert api.post("/api/analyse", json=dict(div="E0", home="Nobody Rovers", away="Arsenal")).json()["sufficient"] is False
    assert api.post("/api/analyse", json=dict(div="E0", home="Arsenal", away="Chelsea", odds_home=.5)).status_code == 422


def test_api_settings_validation_and_auth(api, monkeypatch):
    ok = api.get("/api/settings").json()["slip"]; assert api.put("/api/settings", json={**ok, "min_odds": 3}).status_code == 422 and api.put("/api/settings", json=ok).status_code == 200
    from fsl.api import settings
    monkeypatch.setattr(settings, "admin_token", "t"); assert api.put("/api/settings", json=ok).status_code == 401 and api.put("/api/settings", json=ok, headers={"X-Admin-Token": "t"}).status_code == 200


def test_api_404(api): assert api.get("/api/matches/999999999").status_code == 404 and api.post("/api/jobs/nope").status_code == 404
