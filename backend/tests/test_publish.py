"""Daily publisher with synthetic feeds (software behaviour only)."""
import json
import pandas as pd
from fsl.db import Match, now
from fsl.publish import MET, publish, record, settle_history
from tests.test_system import FEED, eng, feed  # noqa: F401


def test_publish_day_rerun_and_settle(eng, s, tmp_path):
    feed(); a = publish(tmp_path, eng); h = json.loads((tmp_path / "data/history.json").read_text())
    assert len(h) == 1 and a["selections"] and 1.20 <= a["summary"]["odds"] <= 1.40 and a["met"] == (a["status"] in MET)
    b = publish(tmp_path, eng); h2 = json.loads((tmp_path / "data/history.json").read_text())
    assert len(h2) == 1 and b["created_at"] == a["created_at"] and h2[0]["selections"] == h[0]["selections"]       # a rerun never replaces today's slip
    for x in a["selections"]:
        s.add(Match(div=x["div"], date=pd.Timestamp(x["kickoff"]).date(), season=2026, home=x["home"], away=x["away"], hg=2, ag=1, source="t", retrieved_at=now(), quality=1.))
    s.commit(); assert settle_history(s, h2) == 1 and settle_history(s, h2) == 0 and h2[0]["result"]["result"] in ("won", "lost")
    r = record(h2); assert r["met"]["settled"] + r["other"]["settled"] == 1
    t = json.loads((tmp_path / "data/today.json").read_text()); assert t["sources"] and json.loads((tmp_path / "data/upcoming.json").read_text())


def test_outage_then_recovery_same_day(eng, tmp_path, monkeypatch):
    monkeypatch.setattr(eng, "window", lambda s, hours=24: [])
    feed(); FEED["down"] = True; a = publish(tmp_path, eng); assert a["status"] == "INSUFFICIENT DATA" and not a["selections"]
    monkeypatch.undo(); feed(); b = publish(tmp_path, eng); h = json.loads((tmp_path / "data/history.json").read_text()); assert len(h) == 1 and b["selections"]


def test_record_counts_losses():
    H = [dict(met=True, result=dict(result="won", gross_return=1.3)), dict(met=True, result=dict(result="lost", gross_return=0.)), dict(met=True), dict(met=False, result=dict(result="void", gross_return=1.))]
    assert record(H) == dict(met=dict(settled=2, won=1, profit=-.7), other=dict(settled=0, won=0, profit=0))
