"""Map provider team names onto the history's names. Ambiguous names return None instead of a guess."""
import re
import unicodedata
from rapidfuzz import fuzz

ALIAS = {"manchester united": "Man United", "manchester city": "Man City", "nottingham forest": "Nott'm Forest", "wolverhampton wanderers": "Wolves",
         "tottenham hotspur": "Tottenham", "bayern munchen": "Bayern Munich", "fc bayern munchen": "Bayern Munich", "paris saint germain": "Paris SG",
         "athletic club": "Ath Bilbao", "athletic bilbao": "Ath Bilbao", "atletico madrid": "Ath Madrid", "real sociedad": "Sociedad",
         "internazionale": "Inter", "inter milan": "Inter", "ac milan": "Milan", "borussia monchengladbach": "M'gladbach",
         "bayer leverkusen": "Leverkusen", "borussia dortmund": "Dortmund", "eintracht frankfurt": "Ein Frankfurt", "sporting cp": "Sp Lisbon",
         "sporting lisbon": "Sp Lisbon", "sc braga": "Sp Braga", "psv": "PSV Eindhoven", "queens park rangers": "QPR", "real betis": "Betis",
         "celta vigo": "Celta", "espanyol": "Espanol", "rayo vallecano": "Vallecano", "sheffield wednesday": "Sheffield Weds"}
DROP = {"fc", "cf", "afc", "sc", "ac", "as", "ss", "ssc", "cd", "ud", "rcd", "calcio", "club", "de", "sv", "vfl", "vfb", "tsg", "fk", "sk", "1", "04", "05", "1899"}


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]+", " ", s.replace("&", " and ").replace("'", "")).strip()


def core(s):
    t = [w for w in norm(s).split() if w not in DROP]
    return " ".join(t) or norm(s)


def resolve(name, candidates, threshold=84):
    cands = list(candidates)
    if name in cands:
        return name
    a = ALIAS.get(norm(name)) or ALIAS.get(core(name))
    if a in cands:
        return a
    k = core(name)
    sc = sorted(((max(fuzz.ratio(k, core(c)), .95 * fuzz.token_set_ratio(k, core(c))), c) for c in cands), reverse=True)
    if not sc or sc[0][0] < threshold or (len(sc) > 1 and sc[0][0] - sc[1][0] < 4):
        return None
    return sc[0][1]
