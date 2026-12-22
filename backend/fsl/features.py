"""Leak-free chronological features. Training and live serving share this one code path.

For every calendar day, features of ALL that day's matches are read before ANY of that day's results are
absorbed, so a feature can never contain same-day or later information."""
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from .config import country_of
from .goals import fit_goals

GOAL_KINDS = ("poisson", "dc", "bayes")
STATS = ("gf", "ga", "pts", "sf", "sa", "stf", "sta", "opp")


def _dq6():
    return deque(maxlen=6)


class Team:
    __slots__ = ("elo", "all", "home", "away", "last", "season", "sp", "sg", "n")

    def __init__(self, elo):
        self.elo, self.last, self.season, self.sp, self.sg, self.n = elo, None, None, 0, 0, 0
        self.all, self.home, self.away = deque(maxlen=20), deque(maxlen=10), deque(maxlen=10)


def _mean(rows, k, last=None):
    v = [r[k] for r in (list(rows)[-last:] if last else rows) if r[k] == r[k]]
    return float(np.mean(v)) if v else np.nan


class State:
    """Everything known up to (excluding) the next processed day."""

    def __init__(self, refit_days=14, half_life=390., ridge=4., first_fit="2010-07-01"):
        self.teams, self.lg = {}, {}
        self.fits, self.fit_day = {}, {}
        self.refit_days, self.half_life, self.ridge = refit_days, half_life, ridge
        self.first_fit = pd.Timestamp(first_fit)
        self.hist, self._cache = defaultdict(list), {}
        self.h2h = defaultdict(_dq6)
        self.last_date, self.div_last = None, {}

    def _team(self, key, div):
        t = self.teams.get(key)
        if t is None:
            l = self.lg.get(div)
            t = self.teams[key] = Team(l["elo"] - 50 if l and l["n"] > 60 else 1500.)
        return t

    def _league(self, div):
        return self.lg.setdefault(div, dict(n=0, h=1.48, a=1.15, hw=.45, d=.26, ha=60., elo=1500.))

    def _country_df(self, c):
        n = len(self.hist[c])
        if c not in self._cache or self._cache[c][0] != n:
            self._cache[c] = (n, pd.DataFrame(self.hist[c][-9000:], columns=["date", "div", "home", "away", "hg", "ag"]))
        return self._cache[c][1]

    def goal_fits(self, div, day, force=False):
        c = country_of(div)
        if day < self.first_fit:
            return None
        if force or c not in self.fits or (day - self.fit_day[c]).days >= self.refit_days:
            df = self._country_df(c)
            self.fits[c] = {k: fit_goals(df, day, k, self.half_life, self.ridge) for k in GOAL_KINDS} if len(df) > 80 else None
            self.fit_day[c] = day
        return self.fits[c]

    def features(self, div, home, away, day):
        c, l = country_of(div), self._league(div)
        H, A = self._team((c, home), div), self._team((c, away), div)
        f = dict(elo_h=H.elo, elo_a=A.elo, elo_d=H.elo + l["ha"] - A.elo, lg_h=l["h"], lg_a=l["a"], lg_hw=l["hw"],
                 lg_d=l["d"], n_h=H.n, n_a=A.n, month=day.month)
        for s, t, side in (("h", H, H.home), ("a", A, A.away)):
            f[f"rest_{s}"] = min((day - t.last).days, 30) if t.last is not None else 30
            f[f"cong_{s}"] = sum((day - r["date"]).days <= 21 for r in list(t.all)[-7:])
            for k in STATS:
                f[f"{k}10_{s}"] = _mean(t.all, k, 10)
            for k in ("gf", "ga", "pts"):
                f[f"{k}5_{s}"] = _mean(t.all, k, 5); f[f"{k}20_{s}"] = _mean(t.all, k)
                f[f"{k}V_{s}"] = _mean(side, k)
            f[f"cs_{s}"] = float(np.mean([r["ga"] == 0 for r in t.all])) if t.all else np.nan
            f[f"fts_{s}"] = float(np.mean([r["gf"] == 0 for r in t.all])) if t.all else np.nan
            same = t.season == (day.year - (day.month < 7))
            f[f"sppg_{s}"] = t.sp / t.sg if same and t.sg else np.nan
        fits = self.goal_fits(div, day)
        for k in GOAL_KINDS:
            g = fits.get(k) if fits else None
            v = g.predict(div, home, away) if g else (np.nan,) * 4 + (0,)
            f[f"{k}_lh"], f[f"{k}_la"] = v[0], v[1]
            if k == "bayes":
                f["bayes_sh"], f["bayes_sa"], f["n_div"] = v[2], v[3], v[4]
            if k != "poisson":
                f[f"{k}_rho"] = g.rho if g else np.nan
        return f

    def update(self, r):
        """Absorb one finished match (mapping with date/div/home/away/hg/ag and optional shots)."""
        div, day = r["div"], r["date"]
        c, l = country_of(div), self._league(div)
        H, A = self._team((c, r["home"]), div), self._team((c, r["away"]), div)
        hg, ag = r["hg"], r["ag"]
        sh = 1. if hg > ag else .5 if hg == ag else 0.
        e = 1 / (1 + 10 ** (-(H.elo + l["ha"] - A.elo) / 400))
        gd = abs(hg - ag)
        dlt = 22 * (1 if gd <= 1 else 1.4 if gd == 2 else 1.4 + (gd - 2) * .2) * (sh - e)
        oh, oa = H.elo, A.elo
        H.elo += dlt; A.elo -= dlt
        l["ha"] = float(np.clip(l["ha"] + .15 * dlt / 5, 0, 130))
        k = max(1 / (l["n"] + 1), 1 / 600); l["n"] += 1
        for key, v in (("h", hg), ("a", ag), ("hw", sh == 1), ("d", sh == .5), ("elo", (oh + oa) / 2)):
            l[key] += k * (v - l[key])
        g = lambda x: float(r[x]) if x in r and r[x] is not None else np.nan
        S = day.year - (day.month < 7)
        for t, side, gf, ga, sf, sa, stf, sta, opp, pts in (
                (H, H.home, hg, ag, g("hs"), g("as_"), g("hst"), g("ast"), oa, 3 if sh == 1 else 1 if sh == .5 else 0),
                (A, A.away, ag, hg, g("as_"), g("hs"), g("ast"), g("hst"), oh, 3 if sh == 0 else 1 if sh == .5 else 0)):
            row = dict(date=day, gf=gf, ga=ga, pts=pts, sf=sf, sa=sa, stf=stf, sta=sta, opp=opp)
            t.all.append(row); side.append(row); t.last = day; t.n += 1
            if t.season != S:
                t.season, t.sp, t.sg = S, 0, 0
            t.sp += pts; t.sg += 1
        self.hist[c].append((day, div, r["home"], r["away"], hg, ag))
        self.h2h[tuple(sorted((r["home"], r["away"])))].append(
            dict(date=str(day.date()), home=r["home"], away=r["away"], hg=int(hg), ag=int(ag)))
        self.div_last[div] = day; self.last_date = day


def run(df, state=None, collect_from="2012-07-01"):
    """Walk the history day by day. Returns (features aligned to df.index, final state)."""
    state = state or State()
    start, out, ix = pd.Timestamp(collect_from), [], []
    for day, g in df.groupby("date", sort=True):
        recs = g.to_dict("records")
        if day >= start:
            out += [state.features(r["div"], r["home"], r["away"], day) for r in recs]
            ix += list(g.index)
        for r in recs:
            if r["hg"] == r["hg"]:
                state.update(r)
    return pd.DataFrame(out, index=ix), state
