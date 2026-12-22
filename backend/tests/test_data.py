import httpx
import numpy as np
import pandas as pd
import pytest
from fsl.clean import clean, kickoff_utc
from fsl.names import resolve
from fsl.providers.base import NotConfigured, ProviderError
from fsl.providers.sources import ApiFootball, FootballDataCoUk, TheOddsApi


def raw(**k):
    r = dict(Division="E0", MatchDate="2024-01-06", MatchTime="15:00:00", HomeTeam="A", AwayTeam="B", FTHome=2, FTAway=1, OddHome=2.0, OddDraw=3.5,
             OddAway=3.8, Over25=1.9, Under25=1.95, HandiSize=-.3, HandiHome=1.9, HandiAway=2.0)
    return {**r, **k}


def test_duplicates_removed():
    d, rep = clean(pd.DataFrame([raw(), raw(), raw(HomeTeam="C", AwayTeam="D")]))
    assert len(d) == 2 and rep["dropped_duplicates"] == 1


def test_near_duplicate_relisting_removed():
    d, rep = clean(pd.DataFrame([raw(), raw(MatchDate="2024-01-08")]))
    assert len(d) == 1 and rep["dropped_near_duplicates"] == 1


@pytest.mark.parametrize("bad", [dict(OddHome=0), dict(OddHome=float("inf")), dict(OddHome=1.01, OddDraw=1.01, OddAway=1.01), dict(OddHome=50, OddDraw=50, OddAway=50)])
def test_bad_odds_blanked_not_repaired(bad):
    d, _ = clean(pd.DataFrame([raw(**bad)]))
    assert d[["o_h", "o_d", "o_a"]].isna().all().all() and d.hg[0] == 2


def test_missing_values_stay_missing():
    d, _ = clean(pd.DataFrame([raw(OddHome=None, HomeShots=None)]))
    assert np.isnan(d.o_h[0]) and np.isnan(d.hs[0])


def test_quarter_handicap_rounding_restored():
    assert clean(pd.DataFrame([raw()]))[0].ah[0] == -.25


def test_invalid_rows_dropped():
    d, _ = clean(pd.DataFrame([raw(FTHome=-1), raw(AwayTeam="A"), raw(MatchDate="nonsense")]))
    assert len(d) == 0


def test_colombo_conversion():
    d, _ = clean(pd.DataFrame([raw(), raw(MatchDate="2024-07-06", HomeTeam="C")]))
    t = kickoff_utc(d).dt.tz_convert("Asia/Colombo").dt.strftime("%H:%M").tolist()
    assert t == ["20:30", "19:30"]                       # GMT in winter, BST in summer


def test_names():
    c = ["Man United", "Man City", "Arsenal", "Nott'm Forest", "West Ham", "West Brom"]
    assert resolve("Manchester United FC", c) == "Man United" and resolve("Nottingham Forest", c) == "Nott'm Forest"
    assert resolve("Arsenal FC", c) == "Arsenal" and resolve("West", c) is None and resolve("Real Madrid", c) is None


def mock(fn, cls, key="k"):
    return cls(key=key, transport=httpx.MockTransport(fn), backoff=0)


def test_retry_then_success():
    n = []

    def h(r):
        n.append(1); return httpx.Response(503) if len(n) < 3 else httpx.Response(200, json=[{"key": "soccer_epl", "active": True}])
    assert mock(h, TheOddsApi).active() == {"soccer_epl"} and len(n) == 3


def test_auth_failure_not_retried_and_key_not_leaked():
    n = []

    def h(r):
        n.append(1); return httpx.Response(401)
    with pytest.raises(ProviderError) as e:
        mock(h, TheOddsApi, "SECRET").active()
    assert len(n) == 1 and "SECRET" not in str(e.value)


def test_timeout_raises():
    def h(r): raise httpx.ConnectTimeout("x https://host?apiKey=SECRET")
    with pytest.raises(ProviderError) as e: mock(h, TheOddsApi, "SECRET").active()
    assert "SECRET" not in str(e.value)


def test_no_key():
    with pytest.raises(NotConfigured): TheOddsApi("").active()


def test_odds_api_parses_1xbet():
    ev = [dict(home_team="Arsenal", away_team="Chelsea", commence_time="2026-12-26T15:00:00Z", bookmakers=[dict(key="onexbet", last_update="2026-12-26T06:00:00Z", markets=[
        dict(key="h2h", last_update="2026-12-26T06:01:00Z", outcomes=[dict(name="Arsenal", price=1.9), dict(name="Chelsea", price=4.2), dict(name="Draw", price=3.6)]),
        dict(key="totals", last_update="2026-12-26T06:01:00Z", outcomes=[dict(name="Over", price=1.85, point=2.5), dict(name="Under", price=0.5, point=2.5)])])])]
    o = mock(lambda r: httpx.Response(200, json=ev), TheOddsApi).odds("E0")[0]["odds"]
    assert [(x["market"], x["price"]) for x in o] == [("H", 1.9), ("A", 4.2), ("D", 3.6), ("O", 1.85)]      # invalid 0.5 dropped
    assert all(x["bookmaker"] == "onexbet" and x["observed_at"].tzinfo for x in o)


def test_couk_fixtures_parse():
    csv = "\ufeffDiv,Date,Time,HomeTeam,AwayTeam,B365H,B365D,B365A,B365>2.5,B365<2.5,AHh,B365AHH,B365AHA\nE0,26/12/2026,15:00,Arsenal,Chelsea,1.9,3.6,4.2,1.85,,-0.5,1.9,2.0\n"
    f = mock(lambda r: httpx.Response(200, content=csv.encode()), FootballDataCoUk).fixtures()[0]
    assert f["div"] == "E0" and f["kickoff"].isoformat() == "2026-12-26T15:00:00+00:00"
    assert {(x["market"], x["line"]): x["price"] for x in f["odds"]} == {("H", None): 1.9, ("D", None): 3.6, ("A", None): 4.2, ("O", 2.5): 1.85, ("AHH", -.5): 1.9, ("AHA", .5): 2.0}


def test_html_instead_of_csv_is_an_error():
    with pytest.raises(ProviderError): mock(lambda r: httpx.Response(200, text="<html>down</html>"), FootballDataCoUk).fixtures()


def test_api_football_error_body():
    with pytest.raises(ProviderError): mock(lambda r: httpx.Response(200, json=dict(errors={"token": "bad"}, response=[])), ApiFootball).fixtures("2026-12-26")


@pytest.mark.parametrize("at,want", [("2026-12-22T06:35", "2026-12-18T17:00"), ("2026-12-22T14:20", "2026-12-22T13:00"), ("2026-12-26T06:35", "2026-12-25T17:00")])
def test_price_time_is_the_last_collection_already_published(at, want, monkeypatch):
    import datetime as dt
    import fsl.providers.sources as S
    monkeypatch.setattr(S, "now", lambda: dt.datetime.fromisoformat(at + ":00+00:00"))
    d = dt.date.fromisoformat(at[:10]); csv = f"Div,Date,Time,HomeTeam,AwayTeam,B365H,B365D,B365A\nE0,{d:%d/%m/%Y},19:45,Arsenal,Chelsea,1.9,3.6,4.2\n"
    f = mock(lambda r: httpx.Response(200, text=csv), FootballDataCoUk).fixtures()[0]; assert f["observed_at"].isoformat() == want + ":00+00:00"
