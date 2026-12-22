"""Daily static publisher: python -m fsl.publish ../site
Refreshes results and fixtures, settles earlier slips, adds today's slip and writes the page's data files.
history.json is append-only: a published slip's selections, odds and estimates are never rewritten."""
import json
import sys
from datetime import timedelta
from pathlib import Path
import pandas as pd
from sqlalchemy import select
from .config import LEAGUES, settings
from .db import Match, Session, Setting, SlipRow, SourceStatus, now
from .engine import NOT_ACHIEVED, QUALIFIED, WAIT, Engine
from .market import settle, settle_slip

LIMITS = dict(min_odds=1.20, max_odds=1.40, target_prob=.75)
MET = (QUALIFIED, WAIT)


def settle_history(s, hist):
    n = 0
    for h in hist:
        if h.get("result") or not h.get("selections"):
            continue
        out = []
        for x in h["selections"]:
            ko = pd.Timestamp(x["kickoff"]); d = ko.date()
            m = s.scalar(select(Match).where(Match.home == x["home"], Match.away == x["away"], Match.hg.isnot(None),
                                             Match.date.between(d - timedelta(days=1), d + timedelta(days=1))))
            if m: out.append((settle(x["market"], x["line"], m.hg, m.ag), x["odds"], f"{m.hg}-{m.ag}"))
            elif now() > ko + timedelta(days=10): out.append(("void", x["odds"], "no result"))
            else: break
        if len(out) == len(h["selections"]):
            st, ret = settle_slip([(a, b) for a, b, _ in out])
            h["result"] = dict(kind="settled", at=now().isoformat(), result=st, gross_return=ret, legs=[dict(outcome=a, score=c) for a, _, c in out]); n += 1
    return n


def record(hist):
    def r(z):
        z = [h["result"] for h in z if h.get("result") and h["result"]["result"] != "void"]
        return dict(settled=len(z), won=sum(x["result"] == "won" for x in z), profit=round(sum(x["gross_return"] - 1 for x in z), 2))
    return dict(met=r([h for h in hist if h["met"]]), other=r([h for h in hist if not h["met"]]))


def publish(site, eng=None):
    d = Path(site) / "data"; d.mkdir(parents=True, exist_ok=True); eng = eng or Engine()
    hp = d / "history.json"; hist = json.loads(hp.read_text()) if hp.exists() else []
    with Session() as s:
        s.merge(Setting(key="slip", value={**LIMITS, **((s.get(Setting, "slip") or Setting(value={})).value or {}), **LIMITS})); s.commit()
        jobs = {k: eng.job(k, f) for k, f in (("results", eng.update_results), ("fixtures", eng.update_fixtures), ("context", eng.update_context))}
        settled = settle_history(s, hist); s.expire_all()
        today = str(now().astimezone(settings.tz).date()); have = next((h for h in hist if h["date"] == today and h.get("selections")), None)
        if have is None:
            jobs["slip"] = eng.job("slip", eng.daily_slip); s.expire_all()
            row = s.scalar(select(SlipRow).order_by(SlipRow.id.desc()).limit(1))
            if not jobs["slip"]["ok"]: raise RuntimeError(jobs["slip"]["detail"])
            have = dict(id=len(hist) + 1, created_at=row.created_at.isoformat(), status=row.status, met=row.status in MET, model_version=row.model_version, **row.payload)
            if have["met"]: have["reason"] = "The conservative estimate meets the 75% target. Check team news and the price at your bookmaker before kick-off."
            if row.status == NOT_ACHIEVED: have["reason"] = "Today's strongest pick is below the 75% target, so it is not recommended."
            hist = [h for h in hist if h["date"] != today] + [have]
        up = []
        for r in eng.predict_window(s, 48, save=False):
            up.append({k: r.get(k) for k in ("home", "away", "div", "country", "league", "kickoff", "sufficient", "reason", "probs", "xg", "odds_observed_at")}
                      | dict(risk=r["risk"]["level"], rejected=r["risk"]["reject"], best=[{k: m[k] for k in ("label", "odds", "p", "p_market")} for m in sorted((m for m in r.get("markets", []) if m["odds"] and m["single_outcome"]), key=lambda m: -m["p"])[:3]]))
        src = [dict(name=x.name, ok=x.last_error is None, configured=x.configured, error=x.last_error) for x in s.scalars(select(SourceStatus))]
    w = lambda n, x: (d / n).write_text(json.dumps(x, ensure_ascii=False, indent=0, default=str))
    w("history.json", hist)
    w("today.json", dict(slip=have, record=record(hist), sources=src, updated=now().isoformat(), leagues=len(LEAGUES), results=jobs["results"]["detail"], fixtures=jobs["fixtures"]["detail"]))
    w("upcoming.json", up)
    print(json.dumps(dict(date=today, status=have["status"], settled=settled, jobs={k: v["detail"] for k, v in jobs.items()}, sources=src), default=str, indent=1))
    return have


if __name__ == "__main__":
    publish(sys.argv[1] if len(sys.argv) > 1 else "../site")
