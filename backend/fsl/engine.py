"""Daily workflow: refresh results -> fixtures/odds -> predict -> risk filters -> optimise -> append slip.
Never places bets. Never fabricates: any missing ingredient becomes an explicit status."""
import threading
from datetime import date, timedelta, timezone
import joblib
import numpy as np
import pandas as pd
from sqlalchemy import func, select
from . import production
from .config import LEAGUES, LOWER_DIVISIONS, SLIP_DEFAULTS, settings
from .db import (Fixture, JobRun, Match, ModelVersion, Odds, Prediction, Session, Setting, SlipEvent, SlipRow, SourceStatus,
                 append_slip, now)
from .market import label, settle, settle_slip
from .names import resolve
from .optimizer import best_slip, joint_interval
from .providers.base import NotConfigured, ProviderError
from .providers.sources import ApiFootball, FootballDataCoUk, FootballDataOrg, TheOddsApi

LOCK = threading.RLock()
COUK = ["E0", "E1", "E2", "E3", "EC", "SC0", "SC1", "SC2", "SC3", "D1", "D2", "I1", "I2", "SP1", "SP2", "F1", "F2", "N1", "B1", "P1", "T1", "G1"]
QUALIFIED, WAIT, INSUFFICIENT, NOT_ACHIEVED, NO_BET = ("QUALIFIED", "WAIT FOR LINEUP CONFIRMATION", "INSUFFICIENT DATA",
                                                      "TARGET NOT ACHIEVED", "NO QUALIFYING BET TODAY")
aware = lambda t: t if t is None or t.tzinfo else t.replace(tzinfo=timezone.utc)


def get_settings(s):
    row = s.get(Setting, "slip")
    return {**SLIP_DEFAULTS, **(row.value if row else {})}


class Engine:
    def __init__(self, providers=None, bundle=None, state=None):
        self.p = providers or dict(couk=FootballDataCoUk(), odds=TheOddsApi(settings.odds_api_key), apif=ApiFootball(settings.api_football_key),
                                   fdo=FootballDataOrg(settings.football_data_org_key))
        self._b, self._s, self._synced = bundle, state, False

    # ---- lazily loaded model and team state ----
    @property
    def bundle(self):
        if self._b is None:
            with Session() as s:
                v = s.scalar(select(ModelVersion).where(ModelVersion.role == "production").order_by(ModelVersion.created_at.desc()))
            self._b = production.load_bundle(settings.artifacts_dir / v.path if v else None)
        return self._b

    @property
    def state(self):
        with LOCK:
            if self._s is None:
                self._s = joblib.load(settings.artifacts_dir / "state.joblib")
            if not self._synced:
                self.sync_state(); self._synced = True
            return self._s

    def sync_state(self):
        """Absorb database results newer than the stored state, in date order, once each."""
        st = self._s
        if not hasattr(st, "applied"):
            st.applied, st.base_date = set(), st.last_date
        with Session() as s:
            rows = s.scalars(select(Match).where(Match.date > st.base_date.date(), Match.hg.isnot(None)).order_by(Match.date, Match.id)).all()
        n = 0
        for m in rows:
            k = (str(m.date), m.home, m.away)
            if k not in st.applied:
                st.update(dict(div=m.div, date=pd.Timestamp(m.date), home=m.home, away=m.away, hg=m.hg, ag=m.ag, hs=m.hs, as_=m.as_, hst=m.hst, ast=m.ast))
                st.applied.add(k); n += 1
        if n:
            st.fits, st.fit_day = {}, {}
        return n

    def track(self, s, name, fn):
        p = self.p[name]; row = s.get(SourceStatus, p.name) or SourceStatus(name=p.name)
        row.configured, row.last_attempt = p.configured, now()
        s.add(row)
        try:
            out = fn(p); row.last_success, row.last_error, row.rows = now(), None, len(out)
            return out
        except NotConfigured:
            row.last_error = "Awaiting API key"
        except ProviderError as e:
            row.last_error = str(e)[:500]
        except Exception as e:                       # malformed payloads must not take the whole job down
            row.last_error = f"Unexpected payload: {type(e).__name__}"
        finally:
            s.commit()
        return []

    # ---- jobs ----
    def job(self, name, fn):
        with LOCK, Session() as s:
            j = JobRun(job=name); s.add(j); s.commit()
            try:
                j.detail, j.ok = fn(s), True
            except Exception as e:
                s.rollback(); j.detail, j.ok = {"error": f"{type(e).__name__}: {e}"[:500]}, False
            j.finished = now(); s.add(j); s.commit()
            return dict(job=name, ok=j.ok, detail=j.detail)

    def update_results(self, s, seasons=None):
        t = date.today(); cur = t.year - (t.month < 7); added = 0
        for S in seasons or [cur]:
            for div in COUK:
                got = self.track(s, "couk", lambda p: p.results(div, S))
                if len(got) == 0:
                    if (s.get(SourceStatus, self.p["couk"].name).last_error or "").endswith(("ConnectError", "ProxyError")):
                        return dict(added=added, error="source unreachable")
                    continue
                since = got.date.min().date()
                have = {(m.date, m.home, m.away) for m in s.scalars(select(Match).where(Match.div == div, Match.date >= since))}
                known = {x for (x,) in s.execute(select(Match.home).where(Match.div.in_([k for k in LEAGUES if LEAGUES[k][0] == LEAGUES[div][0]])).distinct())}
                for r in got.replace({np.nan: None}).to_dict("records"):
                    if r["date"] is None:
                        continue
                    for side in ("home", "away"):
                        r[side] = resolve(r[side], known) or r[side]
                    k = (r["date"].date(), r["home"], r["away"])
                    if k in have:
                        continue
                    have.add(k); r["date"] = k[0]
                    for c in ("hg", "ag", "hthg", "htag"):
                        r[c] = int(r[c]) if r[c] is not None else None
                    r["time"] = str(r["time"])[:8] if r["time"] else None
                    s.add(Match(**r, season=S, source=self.p["couk"].name, retrieved_at=now(), quality=quality(r))); added += 1
                s.commit()
        if self._s is not None:
            self.sync_state()
        return dict(added=added, state_to=str(s.scalar(select(func.max(Match.date)))))

    def upsert_fixture(self, s, f):
        teams = {t for (c, t) in self.state.teams if c == LEAGUES.get(f["div"], (f["div"],))[0]}
        h, a = resolve(f["home"], teams), resolve(f["away"], teams)
        if f["div"] not in LEAGUES or h is None or a is None or h == a:
            return None
        row = s.scalar(select(Fixture).where(Fixture.div == f["div"], Fixture.home == h, Fixture.away == a,
                                             Fixture.kickoff.between(f["kickoff"] - timedelta(days=2), f["kickoff"] + timedelta(days=2))))
        if row is None:
            row = Fixture(div=f["div"], home=h, away=a, kickoff=f["kickoff"], context={}, source=f["source"]); s.add(row)
        row.kickoff, row.status, row.retrieved_at = f["kickoff"], f.get("status", "scheduled"), now()
        if f.get("api_id"):
            row.context = {**(row.context or {}), "api_id": f["api_id"], "venue": f.get("venue")}
        s.flush()
        for o in f.get("odds", []):
            at = o.get("observed_at") or f.get("observed_at")
            if not s.scalar(select(Odds.id).where(Odds.fixture_id == row.id, Odds.bookmaker == o["bookmaker"], Odds.market == o["market"],
                                                  Odds.line == o["line"] if o["line"] is not None else Odds.line.is_(None), Odds.observed_at == at)):
                s.add(Odds(fixture_id=row.id, bookmaker=o["bookmaker"], market=o["market"], line=o["line"], price=o["price"], observed_at=at, source=f["source"]))
        return row

    def update_fixtures(self, s):
        t = now(); got = self.track(s, "couk", lambda p: p.fixtures())
        divs = {f["div"] for f in got if t <= f["kickoff"] <= t + timedelta(hours=48)}
        if self.p["odds"].configured:
            act = self.track(s, "odds", lambda p: p.active())
            for dv in (divs or p_divs()):
                if TheOddsApi.SPORTS.get(dv) in act:
                    got += self.track(s, "odds", lambda p: p.odds(dv))
        else:
            self.track(s, "odds", lambda p: p.active())
        got += self.track(s, "apif", lambda p: p.fixtures(t.date()) + p.fixtures(t.date() + timedelta(days=1)))
        got += self.track(s, "fdo", lambda p: p.fixtures(t.date(), t.date() + timedelta(days=2)))
        rows = [self.upsert_fixture(s, f) for f in got]; s.commit()
        return dict(received=len(got), matched=sum(r is not None for r in rows), unmatched=[f"{f['div']}: {f['home']} v {f['away']}" for f, r in zip(got, rows) if r is None][:40])

    def update_context(self, s, hours=24):
        """Injuries and confirmed lineups (needs an API-Football key)."""
        n = 0
        for f in self.window(s, hours):
            i = (f.context or {}).get("api_id")
            if i and self.p["apif"].configured:
                inj = self.track(s, "apif", lambda p: p.injuries(i)); lu = self.track(s, "apif", lambda p: p.lineups(i))
                f.context = {**f.context, "injuries": inj, "lineups": lu, "checked_at": now().isoformat()}; n += 1
        s.commit()
        return dict(checked=n)

    def window(self, s, hours=24):
        t = now()
        return s.scalars(select(Fixture).where(Fixture.kickoff > t, Fixture.kickoff <= t + timedelta(hours=hours), Fixture.status == "scheduled").order_by(Fixture.kickoff)).all()

    def prices(self, s, fid):
        """Latest price per market from one bookmaker: 1xBet when present, otherwise the Bet365 reference."""
        obs = s.scalars(select(Odds).where(Odds.fixture_id == fid).order_by(Odds.observed_at)).all()
        for book in dict.fromkeys((settings.preferred_bookmaker, "bet365")):
            b = [o for o in obs if o.bookmaker == book]
            if b:
                newest = max(aware(o.observed_at) for o in b); d = {}
                for o in b:
                    if newest - aware(o.observed_at) < timedelta(hours=1):
                        d[(o.market, o.line)] = o.price
                return book, newest, d
        return None, None, {}

    def predict_window(self, s, hours=24, save=True):
        fx = self.window(s, hours); req, meta = [], []
        for f in fx:
            book, at, pr = self.prices(s, f.id)
            req.append(dict(div=f.div, home=f.home, away=f.away, date=aware(f.kickoff).astimezone(settings.tz).date(), prices=pr)); meta.append((f, book, at))
        res = production.predict(self.bundle, self.state, req)
        out = []
        for (f, book, at), r in zip(meta, res):
            last = self.state.div_last.get(f.div); age = (aware(f.kickoff).date() - last.date()).days if last is not None else None
            r.update(fixture_id=f.id, div=f.div, country=LEAGUES[f.div][0], league=LEAGUES[f.div][1], home=f.home, away=f.away, kickoff=aware(f.kickoff).isoformat(),
                     bookmaker=book, odds_observed_at=at.isoformat() if at else None, history_age_days=age, context=f.context or {})
            r["risk"] = assess(r, get_settings(s))
            if save:
                s.add(Prediction(fixture_id=f.id, model_version=self.bundle["version"], payload=jsonable(r)))
            out.append(r)
        s.commit()
        return out

    def daily_slip(self, s):
        cfg = get_settings(s); preds = self.predict_window(s); t = now(); local = t.astimezone(settings.tz)
        pay = dict(date=str(local.date()), prediction_time=local.isoformat(), timezone=settings.timezone, matches_analysed=len(preds), settings=cfg)
        cand = [(r, m) for r in preds if r["sufficient"] and not r["risk"]["reject"] for m in r["markets"]
                if m["odds"] and m["single_outcome"] and m["price_validated"] and m["sigma"] <= cfg["max_sigma"]]
        pay["matches_qualified"] = len({r["fixture_id"] for r, _ in cand})
        rej = {}
        for r in preds:
            for x in (r["risk"]["reject"] if r["sufficient"] else [r["reason"]]):
                rej[x] = rej.get(x, 0) + 1
        pay["rejections"] = rej
        if not preds:
            return self.save(s, local, INSUFFICIENT, {**pay, "reason": "No upcoming fixtures with data were received for the next 24 hours. Check Data Source Status.", "selections": []})
        if not cand:
            return self.save(s, local, INSUFFICIENT, {**pay, "reason": "Every fixture was rejected by the data-quality checks.", "selections": []})
        b = best_slip([m["odds"] for _, m in cand], [m["p_low"] for _, m in cand], [r["fixture_id"] for r, _ in cand], cfg["min_odds"], cfg["max_odds"], cfg["equivalence_tol"])
        if b is None:
            return self.save(s, local, NO_BET, {**pay, "reason": f"No combination of accepted selections prices between {cfg['min_odds']:.2f} and {cfg['max_odds']:.2f}.", "selections": []})
        legs = [cand[i] for i in b.idx]; p = np.array([m["p"] for _, m in legs]); sg = np.array([m["sigma"] for _, m in legs])
        P = float(p.prod()); lo, hi = joint_interval(p, sg)
        sel = [dict(fixture_id=r["fixture_id"], div=r["div"], country=r["country"], league=r["league"], home=r["home"], away=r["away"], kickoff=r["kickoff"],
                    kickoff_local=pd.Timestamp(r["kickoff"]).tz_convert(settings.timezone).strftime("%Y-%m-%d %H:%M"), market=m["market"], line=m["line"], label=m["label"],
                    odds=m["odds"], dutched=m["dutched"], bookmaker=r["bookmaker"], odds_observed_at=r["odds_observed_at"], p=m["p"], p_market=m["p_market"], sigma=m["sigma"],
                    risk=r["risk"], evidence=evidence(r, m), failure=failure(m, r)) for r, m in legs]
        book = {x["bookmaker"] for x in sel}
        pay.update(selections=sel, summary=dict(legs=len(sel), odds=b.odds, prob=P, prob_lose=1 - P, conservative=b.prob, interval=[lo, hi], breakeven=1 / b.odds, ev=P * b.odds - 1,
                                                worst_case=float(np.clip(p - 2 * sg, .001, 1).prod()), proven_optimal=b.proven, odds_verified_at=min(x["odds_observed_at"] for x in sel),
                                                correlation="One selection per match; residual dependence between matches measured near zero in testing"),
                   bookmaker=", ".join("1xBet" if x == "onexbet" else f"{x} (reference, verify on 1xBet)" for x in sorted(book)))
        if b.prob < cfg["target_prob"]:
            st, why = NOT_ACHIEVED, f"The strongest slip at these odds has an estimated {P:.1%} chance of winning, below the {cfg['target_prob']:.0%} target. No bet is recommended."
        elif not all((x["risk"].get("lineups_confirmed")) for x in sel):
            st, why = WAIT, "The target is met on current data but lineups are not confirmed."
        else:
            st, why = QUALIFIED, "All validated requirements are met."
        return self.save(s, local, st, {**pay, "reason": why})

    def save(self, s, local, status, pay):
        r = append_slip(s, local.date(), status, self.bundle["version"], jsonable(pay))
        return dict(slip_id=r.id, status=status)

    def recheck(self, s):
        """Append an invalidation when price, kick-off or fixture status has moved since the slip was issued."""
        sl = s.scalar(select(SlipRow).order_by(SlipRow.id.desc()).limit(1)); why = []
        if sl is None or not sl.payload.get("selections") or s.scalar(select(SlipEvent.id).where(SlipEvent.slip_id == sl.id)):
            return dict(checked=0)
        cfg = get_settings(s); tot = 1.
        for x in sl.payload["selections"]:
            f = s.get(Fixture, x["fixture_id"]); nm = f"{x['home']} v {x['away']}"
            if f.status != "scheduled": why.append(f"{nm}: match is {f.status}")
            if abs((aware(f.kickoff) - pd.Timestamp(x["kickoff"])).total_seconds()) > 900: why.append(f"{nm}: kick-off moved")
            _, at, pr = self.prices(s, f.id); q = pr.get((x["market"], x["line"]))
            if x["dutched"]:
                k = {"1X": "HD", "X2": "DA", "12": "HA"}[x["market"]]; v = [pr.get((c, None)) for c in k]; q = 1 / (1 / v[0] + 1 / v[1]) if all(v) else None
            if q is None: why.append(f"{nm}: price no longer available")
            else:
                tot *= q
                if abs(q / x["odds"] - 1) > .03: why.append(f"{nm}: price moved {x['odds']:.2f} to {q:.2f}")
            if (f.context or {}).get("lineups") and not x["risk"].get("lineups_confirmed"): why.append(f"{nm}: confirmed lineups published after this prediction")
        if not why and not cfg["min_odds"] - .005 <= tot <= cfg["max_odds"] + .005: why.append(f"Combined odds are now {tot:.2f}")
        if why:
            s.add(SlipEvent(slip_id=sl.id, kind="invalidated", payload=dict(reasons=why))); s.commit()
        return dict(checked=1, invalidated=bool(why), reasons=why)

    def settle(self, s):
        """Settle finished slips from recorded results; postponed matches void after 48 hours."""
        done = {i for (i,) in s.execute(select(SlipEvent.slip_id).where(SlipEvent.kind == "settled"))}; n = 0
        for sl in s.scalars(select(SlipRow)):
            legs = sl.payload.get("selections") or []
            if sl.id in done or not legs: continue
            res = []
            for x in legs:
                ko = pd.Timestamp(x["kickoff"]); d = ko.date()
                m = s.scalar(select(Match).where(Match.home == x["home"], Match.away == x["away"], Match.date.between(d - timedelta(days=1), d + timedelta(days=1)), Match.hg.isnot(None)))
                f = s.get(Fixture, x["fixture_id"])
                if m: res.append((settle(x["market"], x["line"], m.hg, m.ag), x["odds"], f"{m.hg}-{m.ag}"))
                elif f.status in ("postponed", "cancelled", "abandoned") and now() > ko + timedelta(hours=48): res.append(("void", x["odds"], f.status))
                else: break
            if len(res) == len(legs):
                st, ret = settle_slip([(a, b) for a, b, _ in res])
                s.add(SlipEvent(slip_id=sl.id, kind="settled", payload=dict(result=st, gross_return=ret, legs=[dict(outcome=a, score=c) for a, _, c in res]))); n += 1
        s.commit()
        return dict(settled=n)


def p_divs():
    return list(TheOddsApi.SPORTS)


def quality(r):
    k = ("hthg", "hst", "o_h", "o_o25", "o_ahh")
    return round(.5 + .1 * sum(r.get(x) is not None for x in k), 2)


def jsonable(x):
    if isinstance(x, dict): return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)): return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)): return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.bool_): return bool(x)
    return x if isinstance(x, (str, int, bool, type(None))) else str(x)


def assess(r, cfg):
    """Risk factors with a severity; `reject` lists the hard failures that keep a match off any slip."""
    if not r["sufficient"]: return dict(level="reject", score=100, factors=[], reject=[r["reason"]], lineups_confirmed=False)
    fac, rej, f = [], [], r["features"]; c = r.get("context") or {}
    add = lambda n, pts, d: fac.append(dict(name=n, points=pts, detail=d))
    dis = max(m["sigma"] for m in r["markets"] if m["market"] in ("H", "A"))
    if dis > .03: add("Model disagreement", min(int(dis * 400), 30), f"Models differ: standard error {dis:.1%} on the result")
    if r["min_matches"] < cfg["min_team_matches"]: rej.append(f"Fewer than {cfg['min_team_matches']} recent matches for one team")
    elif r["min_matches"] < 30: add("Small sample", 10, f"{r['min_matches']} recent matches for the less-known team")
    if r.get("history_age_days") is None or r["history_age_days"] > cfg["max_history_age_days"]: rej.append("Results history is out of date for this league")
    if r["div"] in LOWER_DIVISIONS and cfg["exclude_lower"]: rej.append("Lower divisions are excluded by the tested policy")
    elif r["div"] in LOWER_DIVISIONS: add("Lower division", 10, "Less information and wider prediction error")
    if f["cong_h"] >= 6 or f["cong_a"] >= 6: add("Fixture congestion", 8, "Six or more league matches in three weeks")
    if min(f["rest_h"], f["rest_a"]) <= 3: add("Short rest", 8, "Three days or fewer since the last league match")
    mk = r["models"].get("market"); gap = abs(mk["H"] - r["models"]["dc"]["H"]) if mk else 0
    if gap > .08: add("Market disagreement", 15, f"The goals model and the bookmaker differ by {gap:.0%} on the home win")
    if not c.get("injuries") and not c.get("checked_at"): add("Injuries unknown", 10, "No injury feed connected")
    elif c.get("injuries"): add("Absences", min(3 * len(c["injuries"]), 15), f"{len(c['injuries'])} players listed out or doubtful")
    lu = len(c.get("lineups") or []) >= 2
    if not lu: add("Lineups unconfirmed", 5, "Published about an hour before kick-off")
    if r.get("odds_observed_at") is None: rej.append("No bookmaker price")
    elif (now() - pd.Timestamp(r["odds_observed_at"])).total_seconds() / 3600 > cfg["max_odds_age_hours"]: rej.append("Bookmaker price is too old")
    sc = min(sum(x["points"] for x in fac), 100)
    return dict(level="reject" if rej else "high" if sc >= 45 else "medium" if sc >= 22 else "low", score=sc, factors=fac, reject=rej, lineups_confirmed=lu)


def evidence(r, m):
    f, x = r["features"], r["xg"]
    e = [f"Expected goals {x['home']:.2f} v {x['away']:.2f}", f"Elo {f['elo_h']:.0f} v {f['elo_a']:.0f}"]
    if f["pts10_h"] is not None and f["pts10_a"] is not None: e.append(f"Points per game over the last 10: {f['pts10_h']:.1f} v {f['pts10_a']:.1f}")
    if m["p_market"]: e.append(f"Bookmaker's margin-free estimate {m['p_market']:.1%} against {m['p']:.1%} here")
    return e


def failure(m, r):
    h, a = r["home"], r["away"]
    t = {"H": f"{a} avoid defeat", "A": f"{h} avoid defeat", "D": "Either side wins", "1X": f"{a} win", "X2": f"{h} win", "12": "The match is drawn",
         "O": "Two goals or fewer" if m["line"] == 2.5 else "Too few goals", "U": "Three goals or more" if m["line"] == 2.5 else "Too many goals"}
    return f"{t.get(m['market'], 'The handicap is not covered')} ({1 - m['p']:.0%} likely)"
