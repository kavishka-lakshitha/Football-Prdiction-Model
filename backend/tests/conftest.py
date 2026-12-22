import os
import tempfile
from pathlib import Path

_tmp = tempfile.mkdtemp()
os.environ["FSL_DATABASE_URL"] = os.environ.get("TEST_DATABASE_URL", f"sqlite:///{_tmp}/t.db")
for k in ("FSL_API_FOOTBALL_KEY", "FSL_ODDS_API_KEY", "FSL_FOOTBALL_DATA_ORG_KEY", "FSL_ADMIN_TOKEN"):
    os.environ[k] = ""
import pytest
from sqlalchemy import text


@pytest.fixture(scope="session", autouse=True)
def schema():
    from fsl.db import Base, engine
    from fsl.seed import migrate
    if engine.dialect.name != "sqlite":
        with engine.begin() as c:
            c.execute(text("DROP SCHEMA public CASCADE")); c.execute(text("CREATE SCHEMA public"))
    migrate()


@pytest.fixture
def s():
    from fsl.db import Session
    with Session() as x:
        yield x


@pytest.fixture(scope="session")
def artifacts():
    from fsl.config import settings
    if not list(settings.artifacts_dir.glob("model-*.joblib")):
        pytest.skip("trained artifacts not present")
    return Path(settings.artifacts_dir)
