"""Model 10 (market probabilities) and all bet-market arithmetic: margin removal, pricing, settlement."""
import numpy as np


def devig(odds, method="power"):
    """Remove the bookmaker margin. odds: (N, k). Methods: proportional | power | shin."""
    q = 1 / np.asarray(odds, float)
    B = q.sum(1, keepdims=True)
    if method == "proportional":
        return q / B
    if method == "power":
        k = np.ones_like(B)
        for _ in range(30):
            pk = q ** k
            step = (pk.sum(1, keepdims=True) - 1) / (pk * np.log(q)).sum(1, keepdims=True)
            k = k - step
            if np.nanmax(np.abs(step), initial=0) < 1e-10:
                break
        return q ** k
    if method == "shin":
        lo, hi = np.zeros_like(B), np.full_like(B, .4)
        f = lambda z: (np.sqrt(z * z + 4 * (1 - z) * q * q / B) - z) / (2 * (1 - z))
        for _ in range(50):
            z = (lo + hi) / 2
            over = f(z).sum(1, keepdims=True) > 1
            lo, hi = np.where(over, z, lo), np.where(over, hi, z)
        p = f((lo + hi) / 2)
        return p / p.sum(1, keepdims=True)
    raise ValueError(method)


def dutch(*odds):
    """Price obtained by splitting one stake over mutually exclusive outcomes (e.g. 1X = Home + Draw)."""
    return 1 / sum(1 / np.asarray(o, float) for o in odds)


# ---- settlement -------------------------------------------------------------------------------------------
WIN, HALF_WIN, PUSH, HALF_LOSS, LOSS, VOID = "win", "half_win", "push", "half_loss", "loss", "void"


def _line(margin, line):
    """Settle `margin + line` for an Asian line, splitting quarter lines into two half stakes."""
    lines = [line] if abs(line * 2 - round(line * 2)) < 1e-9 else [line - .25, line + .25]
    s = sum(np.sign(margin + l) for l in lines) / len(lines)
    return {1.: WIN, .5: HALF_WIN, 0.: PUSH, -.5: HALF_LOSS, -1.: LOSS}[float(s)]


def settle(market, line, hg, ag, status="finished"):
    """Outcome of one selection. Postponed/abandoned matches are void."""
    if status != "finished" or hg is None or ag is None or hg != hg or ag != ag:
        return VOID
    d, t = hg - ag, hg + ag
    w = lambda c: WIN if c else LOSS
    simple = {"H": d > 0, "D": d == 0, "A": d < 0, "1X": d >= 0, "X2": d <= 0, "12": d != 0, "HTO0.5": hg > 0,
              "ATO0.5": ag > 0, "BTTS": hg > 0 and ag > 0, "NOBTTS": hg == 0 or ag == 0}
    if market in simple:
        return w(simple[market])
    if market == "DNBH":
        return _line(d, 0.)
    if market == "DNBA":
        return _line(-d, 0.)
    if market == "AHH":
        return _line(d, line)
    if market == "AHA":
        return _line(-d, line)
    if market in ("O", "ATO"):
        return _line(t, -line)
    if market in ("U", "ATU"):
        return _line(-t, line)
    raise ValueError(f"unknown market {market}")


def leg_return(outcome, odds):
    """Gross return per unit staked on one leg."""
    return {WIN: odds, HALF_WIN: (odds + 1) / 2, PUSH: 1., VOID: 1., HALF_LOSS: .5, LOSS: 0.}[outcome]


def settle_slip(legs):
    """legs: [(outcome, odds)]. Returns (status, gross return). A void leg counts at odds 1.00."""
    r = 1.
    for o, p in legs:
        r *= leg_return(o, p)
    if legs and all(o in (VOID, PUSH) for o, _ in legs):
        return "void", 1.
    if r == 0:
        return "lost", 0.
    return ("won" if r > 1 else "partial"), r


GRID_MARKETS = [("H", None), ("D", None), ("A", None), ("1X", None), ("X2", None), ("12", None), ("DNBH", None),
                ("DNBA", None), ("O", .5), ("O", 1.5), ("O", 2.5), ("U", 2.5), ("U", 3.5), ("U", 4.5), ("U", 5.5),
                ("HTO0.5", None), ("ATO0.5", None), ("BTTS", None), ("NOBTTS", None)]
NAMES = {"H": "Home win", "D": "Draw", "A": "Away win", "1X": "Home or draw", "X2": "Away or draw",
         "12": "Home or away", "DNBH": "Home, draw no bet", "DNBA": "Away, draw no bet",
         "HTO0.5": "Home team over 0.5", "ATO0.5": "Away team over 0.5", "BTTS": "Both teams to score",
         "NOBTTS": "Both teams not to score"}


def label(market, line=None):
    if market in NAMES:
        return NAMES[market]
    if market in ("O", "ATO"):
        return f"Over {line:g} goals"
    if market in ("U", "ATU"):
        return f"Under {line:g} goals"
    return f"{'Home' if market == 'AHH' else 'Away'} handicap {line:+g}"


def outcome_probs(M, market, line=None):
    """Probability of each settlement outcome from one scoreline matrix (n, n)."""
    out = {}
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            o = settle(market, line, i, j)
            out[o] = out.get(o, 0.) + float(M[i, j])
    return out


def fair_odds(pr):
    """Price at which expected value is zero, allowing for pushes and half results."""
    w, hw, hl, l = (pr.get(k, 0.) for k in (WIN, HALF_WIN, HALF_LOSS, LOSS))
    return 1 + (l + hl / 2) / (w + hw / 2) if w + hw > 0 else float("inf")


def expected_value(pr, odds):
    return sum(p * leg_return(o, odds) for o, p in pr.items()) - 1
