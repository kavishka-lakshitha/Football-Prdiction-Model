"""Load, validate and de-duplicate match records. Bad odds are blanked and counted, never repaired."""
import numpy as np
import pandas as pd

RENAME = dict(Division="div", MatchDate="date", MatchTime="time", HomeTeam="home", AwayTeam="away", FTHome="hg",
              FTAway="ag", HTHome="hthg", HTAway="htag", HomeShots="hs", AwayShots="as_", HomeTarget="hst",
              AwayTarget="ast", HomeCorners="hc", AwayCorners="ac", OddHome="o_h", OddDraw="o_d", OddAway="o_a",
              MaxHome="m_h", MaxDraw="m_d", MaxAway="m_a", Over25="o_o25", Under25="o_u25", MaxOver25="m_o25",
              MaxUnder25="m_u25", HandiSize="ah", HandiHome="o_ahh", HandiAway="o_aha")
COLS = list(RENAME.values())
ODDS_SETS = [(["o_h", "o_d", "o_a"], 1.0, 1.25), (["m_h", "m_d", "m_a"], .90, 1.20), (["o_o25", "o_u25"], 1.0, 1.20),
             (["m_o25", "m_u25"], .90, 1.20), (["o_ahh", "o_aha"], 1.0, 1.20)]


def season_of(d: pd.Series) -> pd.Series:
    return d.dt.year - (d.dt.month < 7).astype(int)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = raw.rename(columns=RENAME)
    for c in COLS:
        if c not in df:
            df[c] = np.nan
    df = df[COLS].copy()
    rep = {"rows_in": len(df)}
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    bad = df[["date", "home", "away", "div"]].isna().any(axis=1) | (df.home == df.away)
    rep["dropped_missing_identity"] = int(bad.sum())
    df = df[~bad]
    num = [c for c in COLS if c not in ("div", "date", "time", "home", "away")]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    neg = (df.hg < 0) | (df.ag < 0) | (df.hg > 20) | (df.ag > 20)
    df = df[~neg]
    rep["dropped_invalid_score"] = int(neg.sum())
    n = len(df)
    df = df.sort_values(["date", "div", "home"], kind="stable").drop_duplicates(["date", "home", "away"], keep="last")
    rep["dropped_duplicates"] = n - len(df)
    # the same fixture re-listed within 3 days (postponement artefact) with an identical score
    g = df.groupby(["div", "home", "away"])
    near = (g.date.diff().dt.days <= 3) & (g.hg.diff() == 0) & (g.ag.diff() == 0)
    rep["dropped_near_duplicates"] = int(near.sum())
    df = df[~near]
    for cols, lo, hi in ODDS_SETS:
        o = df[cols]
        book = (1 / o).sum(axis=1, min_count=len(cols))
        ok = (o > 1.0).all(axis=1) & book.between(lo, hi)
        rep["blanked_" + "_".join(cols)] = int((o.notna().all(axis=1) & ~ok).sum())
        df.loc[~ok, cols] = np.nan
    # source rounds quarter handicaps to one decimal (-0.3 means -0.25, -0.8 means -0.75)
    df["ah"] = (df.ah * 4).round() / 4
    df["season"] = season_of(df.date)
    df = df.reset_index(drop=True)
    rep["rows_out"] = len(df)
    return df, rep


def load_history(path) -> tuple[pd.DataFrame, dict]:
    df, rep = clean(pd.read_csv(path, low_memory=False))
    n = len(df)
    df = df[df.hg.notna() & df.ag.notna()].reset_index(drop=True)
    rep["dropped_no_result"] = n - len(df)
    return df, rep


def kickoff_utc(df: pd.DataFrame) -> pd.Series:
    """Source times are UK local; missing times are assumed 15:00 and flagged by the caller."""
    t = df.time.fillna("15:00:00").astype(str).str.slice(0, 5)
    ts = pd.to_datetime(df.date.dt.strftime("%Y-%m-%d") + " " + t, errors="coerce")
    ts = ts.fillna(df.date + pd.Timedelta(hours=15))
    return ts.dt.tz_localize("Europe/London", ambiguous=True, nonexistent="shift_forward").dt.tz_convert("UTC")
