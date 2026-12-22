"""Adapters. Each returns plain dicts carrying `source` and UTC timestamps."""
import io
from datetime import datetime, timezone
import pandas as pd
from .base import Provider, ProviderError

utc = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)
now = lambda: datetime.now(timezone.utc)


def _float(x):
    try:
        v = float(x)
        return v if v > 1.0 and v == v else None
    except (TypeError, ValueError):
        return None


class FootballDataCoUk(Provider):
    """Free, no key. Results plus pre-match odds; fixtures.csv lists upcoming games. Fixture odds are snapshots
    collected on Friday (weekend) and Tuesday (midweek), so they are a reference price, not a live quote."""
    name, base, needs_key = "football-data.co.uk", "https://www.football-data.co.uk", False
    BOOKS = {"B365": "bet365", "BW": "bwin", "Max": "market_max", "Avg": "market_avg"}

    def _csv(self, path):
        r = self.get(path)
        try:
            df = pd.read_csv(io.BytesIO(r.content), encoding="utf-8-sig", encoding_errors="replace", on_bad_lines="skip")
        except Exception as e:
            raise ProviderError(f"{self.name}: unreadable CSV at {path}") from e
        df.columns = [c.strip().lstrip("\ufeff").replace("ï»¿", "") for c in df.columns]
        if "HomeTeam" not in df.columns:
            raise ProviderError(f"{self.name}: unexpected columns at {path}")
        return df.dropna(subset=["HomeTeam", "AwayTeam", "Date"])

    def results(self, div, season):
        df = self._csv(f"/mmz4281/{season % 100:02d}{(season + 1) % 100:02d}/{div}.csv")
        g = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df else float("nan")
        out = pd.DataFrame(dict(
            div=div, date=pd.to_datetime(df.Date, dayfirst=True, format="mixed", errors="coerce"), time=df.get("Time"),
            home=df.HomeTeam.str.strip(), away=df.AwayTeam.str.strip(), hg=g("FTHG"), ag=g("FTAG"), hthg=g("HTHG"), htag=g("HTAG"),
            hs=g("HS"), as_=g("AS"), hst=g("HST"), ast=g("AST"), hc=g("HC"), ac=g("AC"), o_h=g("B365H"), o_d=g("B365D"), o_a=g("B365A"),
            m_h=g("MaxH"), m_d=g("MaxD"), m_a=g("MaxA"), o_o25=g("B365>2.5"), o_u25=g("B365<2.5"), m_o25=g("Max>2.5"), m_u25=g("Max<2.5"),
            ah=g("AHh"), o_ahh=g("B365AHH"), o_aha=g("B365AHA")))
        return out[out.hg.notna() & out.ag.notna()]

    def fixtures(self):
        df = self._csv("/fixtures.csv")
        t = now(); out = []
        for r in df.to_dict("records"):
            d = pd.to_datetime(r["Date"], dayfirst=True, errors="coerce")
            if pd.isna(d):
                continue
            hh = str(r.get("Time") or "15:00")[:5]
            ko = pd.Timestamp(f"{d.date()} {hh if ':' in hh else '15:00'}").tz_localize("Europe/London").tz_convert("UTC").to_pydatetime()
            odds = []
            for pre, book in self.BOOKS.items():
                for c, mk, ln in ((f"{pre}H", "H", None), (f"{pre}D", "D", None), (f"{pre}A", "A", None), (f"{pre}>2.5", "O", 2.5), (f"{pre}<2.5", "U", 2.5)):
                    if (p := _float(r.get(c))):
                        odds.append(dict(bookmaker=book, market=mk, line=ln, price=p))
                if (ln := r.get("AHh")) == ln and ln is not None:
                    for c, mk, sg in ((f"{pre}AHH", "AHH", 1), (f"{pre}AHA", "AHA", -1)):
                        if (p := _float(r.get(c))):
                            odds.append(dict(bookmaker=book, market=mk, line=sg * float(ln), price=p))
            # odds are taken on the latest Tuesday 13:00 / Friday 17:00 UK collection before both now and kick-off
            lim = min(pd.Timestamp(ko), pd.Timestamp(t)); obs = lim.tz_convert("Europe/London")
            for _ in range(8):
                if obs.dayofweek in (1, 4) and (c := obs.normalize() + pd.Timedelta(hours=13 if obs.dayofweek == 1 else 17)) <= lim:
                    obs = c; break
                obs = obs.normalize() - pd.Timedelta(seconds=1)
            out.append(dict(div=str(r["Div"]).strip(), home=r["HomeTeam"].strip(), away=r["AwayTeam"].strip(), kickoff=ko, status="scheduled",
                            odds=odds, observed_at=min(obs.tz_convert("UTC").to_pydatetime(), t), source=self.name))
        return out


class TheOddsApi(Provider):
    """Live prices including 1xBet (region `eu`, bookmaker `onexbet`). 1 credit per market per region per call."""
    name, base = "the-odds-api", "https://api.the-odds-api.com"
    SPORTS = {"E0": "soccer_epl", "E1": "soccer_efl_champ", "E2": "soccer_england_league1", "E3": "soccer_england_league2",
              "D1": "soccer_germany_bundesliga", "D2": "soccer_germany_bundesliga2", "I1": "soccer_italy_serie_a", "I2": "soccer_italy_serie_b",
              "SP1": "soccer_spain_la_liga", "SP2": "soccer_spain_segunda_division", "F1": "soccer_france_ligue_one", "F2": "soccer_france_ligue_two",
              "N1": "soccer_netherlands_eredivisie", "B1": "soccer_belgium_first_div", "P1": "soccer_portugal_primeira_liga",
              "T1": "soccer_turkey_super_league", "G1": "soccer_greece_super_league", "SC0": "soccer_spl"}

    def active(self):
        return {s["key"] for s in self.get("/v4/sports", apiKey=self.key).json() if s.get("active")}

    def odds(self, div, markets="h2h,totals"):
        if div not in self.SPORTS:
            return []
        js = self.get(f"/v4/sports/{self.SPORTS[div]}/odds", apiKey=self.key, regions="eu", markets=markets, oddsFormat="decimal").json()
        out = []
        for e in js:
            od = []
            for b in e.get("bookmakers", []):
                for m in b.get("markets", []):
                    ts = utc(m.get("last_update") or b.get("last_update"))
                    for o in m["outcomes"]:
                        p, ln, mk = _float(o.get("price")), o.get("point"), None
                        if m["key"] == "h2h":
                            mk = "H" if o["name"] == e["home_team"] else "A" if o["name"] == e["away_team"] else "D"
                        elif m["key"] == "totals":
                            mk = "O" if o["name"] == "Over" else "U"
                        elif m["key"] == "spreads":
                            mk = "AHH" if o["name"] == e["home_team"] else "AHA"
                        if p and mk:
                            od.append(dict(bookmaker=b["key"], market=mk, line=ln, price=p, observed_at=ts))
            out.append(dict(div=div, home=e["home_team"], away=e["away_team"], kickoff=utc(e["commence_time"]), status="scheduled", odds=od, source=self.name))
        return out


class ApiFootball(Provider):
    """Fixture status, injuries/suspensions and confirmed lineups."""
    name, base = "api-football", "https://v3.football.api-sports.io"
    LEAGUES = {"E0": 39, "E1": 40, "E2": 41, "E3": 42, "D1": 78, "D2": 79, "I1": 135, "I2": 136, "SP1": 140, "SP2": 141, "F1": 61,
               "F2": 62, "N1": 88, "B1": 144, "P1": 94, "T1": 203, "G1": 197, "SC0": 179}

    def _r(self, path, **p):
        js = self.get(path, headers={"x-apisports-key": self.key}, **p).json()
        if js.get("errors"):
            raise ProviderError(f"{self.name}: {'; '.join(map(str, js['errors'].values() if isinstance(js['errors'], dict) else js['errors']))[:200]}")
        return js["response"]

    def fixtures(self, day):
        inv = {v: k for k, v in self.LEAGUES.items()}
        st = {"PST": "postponed", "CANC": "cancelled", "ABD": "abandoned", "FT": "finished", "NS": "scheduled", "TBD": "scheduled"}
        return [dict(api_id=f["fixture"]["id"], div=inv[f["league"]["id"]], home=f["teams"]["home"]["name"], away=f["teams"]["away"]["name"],
                     kickoff=utc(f["fixture"]["date"]), venue=(f["fixture"].get("venue") or {}).get("name"),
                     status=st.get(f["fixture"]["status"]["short"], "in_play"), hg=f["goals"]["home"], ag=f["goals"]["away"], source=self.name)
                for f in self._r("/fixtures", date=str(day)) if f["league"]["id"] in inv]

    def injuries(self, api_id):
        return [dict(team=i["team"]["name"], player=i["player"]["name"], type=i["player"].get("type"), reason=i["player"].get("reason"))
                for i in self._r("/injuries", fixture=api_id)]

    def lineups(self, api_id):
        return [dict(team=l["team"]["name"], formation=l.get("formation"), start=[p["player"]["name"] for p in l.get("startXI", [])])
                for l in self._r("/fixtures/lineups", fixture=api_id)]


class FootballDataOrg(Provider):
    """Fallback fixture list for 12 major competitions."""
    name, base = "football-data.org", "https://api.football-data.org"
    COMP = {"PL": "E0", "ELC": "E1", "BL1": "D1", "SA": "I1", "PD": "SP1", "FL1": "F1", "DED": "N1", "PPL": "P1", "BSA": "BRA"}

    def fixtures(self, d0, d1):
        js = self.get("/v4/matches", headers={"X-Auth-Token": self.key}, dateFrom=str(d0), dateTo=str(d1)).json()
        return [dict(div=self.COMP[m["competition"]["code"]], home=m["homeTeam"]["name"], away=m["awayTeam"]["name"], kickoff=utc(m["utcDate"]),
                     status=m["status"].lower(), odds=[], source=self.name) for m in js.get("matches", []) if m["competition"]["code"] in self.COMP]
