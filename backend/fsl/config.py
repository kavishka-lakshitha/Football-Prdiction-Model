"""Central configuration. Secrets come only from environment variables / .env."""
from pathlib import Path
from zoneinfo import ZoneInfo
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_prefix="FSL_", extra="ignore")

    database_url: str = f"sqlite:///{ROOT / 'fsl.db'}"
    data_dir: Path = ROOT / "data"
    artifacts_dir: Path = ROOT / "artifacts"
    api_football_key: str = ""
    odds_api_key: str = ""
    football_data_org_key: str = ""
    admin_token: str = ""            # when set, POST/PUT endpoints require X-Admin-Token
    preferred_bookmaker: str = "onexbet"
    timezone: str = "Asia/Colombo"
    enable_scheduler: bool = False
    cors_origins: str = "http://localhost:3000"
    history_url: str = ("https://raw.githubusercontent.com/xgabora/"
                        "Club-Football-Match-Data-2000-2025/main/data/Matches.csv")

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)


settings = Settings()

# User-editable defaults (persisted in app_settings). The risk limits equal the policy frozen before the final test.
SLIP_DEFAULTS = dict(
    min_odds=1.95, max_odds=2.00, target_prob=0.75, max_sigma=0.025, min_team_matches=10, exclude_lower=True,
    max_odds_age_hours=78.0,          # the tested prices were Friday/Tuesday snapshots, so up to about this old
    max_history_age_days=21, equivalence_tol=0.005,
)

# Chronological split (season = year in which it starts; July cut-off)
TRAIN_END, VALID = 2016, (2017, 2018)      # base training / hyper-parameter validation
DEV = (2019, 2020)                          # ensemble + calibration + risk-filter development
TEST = (2021, 2022, 2023, 2024, 2025, 2026)  # final evaluation, walk-forward, never tuned on
FIRST_OOS = 2017

LEAGUES = {
    "E0": ("England", "Premier League"), "E1": ("England", "Championship"), "E2": ("England", "League One"),
    "E3": ("England", "League Two"), "EC": ("England", "National League"),
    "SC0": ("Scotland", "Premiership"), "SC1": ("Scotland", "Championship"), "SC2": ("Scotland", "League One"),
    "SC3": ("Scotland", "League Two"), "D1": ("Germany", "Bundesliga"), "D2": ("Germany", "2. Bundesliga"),
    "I1": ("Italy", "Serie A"), "I2": ("Italy", "Serie B"), "SP1": ("Spain", "La Liga"),
    "SP2": ("Spain", "Segunda División"), "F1": ("France", "Ligue 1"), "F2": ("France", "Ligue 2"),
    "N1": ("Netherlands", "Eredivisie"), "B1": ("Belgium", "Pro League"), "P1": ("Portugal", "Primeira Liga"),
    "T1": ("Türkiye", "Süper Lig"), "G1": ("Greece", "Super League"), "ARG": ("Argentina", "Primera División"),
    "AUT": ("Austria", "Bundesliga"), "BRA": ("Brazil", "Série A"), "CHN": ("China", "Super League"),
    "DEN": ("Denmark", "Superliga"), "FIN": ("Finland", "Veikkausliiga"), "IRL": ("Ireland", "Premier Division"),
    "JAP": ("Japan", "J1 League"), "MEX": ("Mexico", "Liga MX"), "NOR": ("Norway", "Eliteserien"),
    "POL": ("Poland", "Ekstraklasa"), "ROM": ("Romania", "Liga I"), "RUS": ("Russia", "Premier League"),
    "SUI": ("Switzerland", "Super League"), "SWE": ("Sweden", "Allsvenskan"), "USA": ("USA", "MLS"),
}
LOWER_DIVISIONS = {"E2", "E3", "EC", "SC1", "SC2", "SC3"}


def country_of(div: str) -> str:
    return LEAGUES.get(div, (div, div))[0]
