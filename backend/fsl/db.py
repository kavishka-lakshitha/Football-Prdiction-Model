"""Database schema (PostgreSQL or SQLite). predictions, slips and *_events are append-only: database triggers
(see alembic/versions) reject UPDATE and DELETE, and slips form a SHA-256 hash chain."""
import hashlib
import json
from datetime import datetime, timezone
from sqlalchemy import (JSON, Boolean, Date, DateTime, Float, ForeignKey, Index, Integer, String, Text, TypeDecorator, UniqueConstraint,
                        create_engine, select)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from .config import settings


def now():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class UTC(TypeDecorator):
    """SQLite drops time zones; store UTC and always return time-zone-aware values."""
    impl, cache_ok = DateTime(timezone=True), True

    def process_bind_param(self, v, dialect):
        return v if v is None else (v.replace(tzinfo=timezone.utc) if v.tzinfo is None else v.astimezone(timezone.utc))

    def process_result_value(self, v, dialect):
        return v if v is None or v.tzinfo else v.replace(tzinfo=timezone.utc)


F, S, I, T = Float, String, Integer, UTC()
opt = lambda t, **k: mapped_column(t, nullable=True, **k)


class Match(Base):
    __tablename__ = "matches"
    __table_args__ = (UniqueConstraint("date", "home", "away"), Index("ix_match_div_date", "div", "date"))
    id: Mapped[int] = mapped_column(primary_key=True)
    div: Mapped[str] = mapped_column(S(8)); date = mapped_column(Date, index=True); time = opt(S(8))
    season = mapped_column(I); home = mapped_column(S(80), index=True); away = mapped_column(S(80), index=True)
    hg = opt(I); ag = opt(I); hthg = opt(I); htag = opt(I)
    hs = opt(F); as_ = opt(F); hst = opt(F); ast = opt(F); hc = opt(F); ac = opt(F)
    o_h = opt(F); o_d = opt(F); o_a = opt(F); m_h = opt(F); m_d = opt(F); m_a = opt(F)
    o_o25 = opt(F); o_u25 = opt(F); m_o25 = opt(F); m_u25 = opt(F); ah = opt(F); o_ahh = opt(F); o_aha = opt(F)
    source = mapped_column(S(40)); retrieved_at = mapped_column(T); quality = mapped_column(F)


class TestPrediction(Base):
    """Out-of-sample predictions made during the walk-forward test (pre-match information only)."""
    __tablename__ = "test_predictions"
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"), primary_key=True)
    p_h = mapped_column(F); p_d = mapped_column(F); p_a = mapped_column(F); p_over = mapped_column(F)
    lh = mapped_column(F); la = mapped_column(F); rho = mapped_column(F); models = mapped_column(JSON)


class Fixture(Base):
    __tablename__ = "fixtures"
    __table_args__ = (UniqueConstraint("div", "home", "away", "kickoff"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    div = mapped_column(S(8)); home = mapped_column(S(80)); away = mapped_column(S(80)); kickoff = mapped_column(T, index=True)
    status = mapped_column(S(20), default="scheduled"); context = mapped_column(JSON, default=dict)
    source = mapped_column(S(40)); retrieved_at = mapped_column(T, default=now)


class Odds(Base):
    __tablename__ = "odds_observations"
    __table_args__ = (Index("ix_odds_fx", "fixture_id", "bookmaker", "observed_at"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    fixture_id = mapped_column(ForeignKey("fixtures.id")); bookmaker = mapped_column(S(40)); market = mapped_column(S(10))
    line = opt(F); price = mapped_column(F); observed_at = mapped_column(T); retrieved_at = mapped_column(T, default=now)
    source = mapped_column(S(40))


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at = mapped_column(T, default=now, index=True); fixture_id = mapped_column(ForeignKey("fixtures.id"), index=True)
    model_version = mapped_column(S(40)); payload = mapped_column(JSON)


class SlipRow(Base):
    __tablename__ = "slips"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at = mapped_column(T, default=now, index=True); slip_date = mapped_column(Date, index=True)
    status = mapped_column(S(40)); model_version = mapped_column(S(40)); payload = mapped_column(JSON)
    prev_hash = mapped_column(S(64)); hash = mapped_column(S(64))


class SlipEvent(Base):
    """Append-only: invalidations and settlements never touch the original slip."""
    __tablename__ = "slip_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    slip_id = mapped_column(ForeignKey("slips.id"), index=True); at = mapped_column(T, default=now)
    kind = mapped_column(S(20)); payload = mapped_column(JSON)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    version: Mapped[str] = mapped_column(S(40), primary_key=True)
    created_at = mapped_column(T, default=now); role = mapped_column(S(20)); path = mapped_column(S(200)); metrics = mapped_column(JSON)


class SourceStatus(Base):
    __tablename__ = "source_status"
    name: Mapped[str] = mapped_column(S(40), primary_key=True)
    configured = mapped_column(Boolean); last_success = opt(T); last_attempt = opt(T); last_error = opt(Text); rows = opt(I)


class JobRun(Base):
    __tablename__ = "job_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    job = mapped_column(S(40)); started = mapped_column(T, default=now); finished = opt(T); ok = opt(Boolean); detail = opt(JSON)


class Setting(Base):
    __tablename__ = "app_settings"
    key: Mapped[str] = mapped_column(S(40), primary_key=True); value = mapped_column(JSON)


def make_engine(url=None):
    url = url or settings.database_url
    kw = dict(connect_args={"check_same_thread": False, "timeout": 30}) if url.startswith("sqlite") else dict(pool_pre_ping=True)
    return create_engine(url, **kw)


engine = make_engine()
Session = sessionmaker(engine, expire_on_commit=False)


def slip_hash(prev, created_at, slip_date, status, version, payload):
    c = created_at.astimezone(timezone.utc) if created_at.tzinfo else created_at.replace(tzinfo=timezone.utc)
    body = json.dumps([prev, c.isoformat(), str(slip_date), status, version, payload], sort_keys=True, default=str)
    return hashlib.sha256(body.encode()).hexdigest()


def append_slip(s, slip_date, status, version, payload):
    last = s.scalar(select(SlipRow).order_by(SlipRow.id.desc()).limit(1))
    prev, t = last.hash if last else "0" * 64, now()
    payload = json.loads(json.dumps(payload, default=str))
    row = SlipRow(created_at=t, slip_date=slip_date, status=status, model_version=version, payload=payload, prev_hash=prev,
                  hash=slip_hash(prev, t, slip_date, status, version, payload))
    s.add(row); s.commit()
    return row


def verify_chain(s):
    prev, n = "0" * 64, 0
    for r in s.scalars(select(SlipRow).order_by(SlipRow.id)):
        if r.prev_hash != prev or r.hash != slip_hash(prev, r.created_at, r.slip_date, r.status, r.model_version, r.payload):
            return dict(valid=False, broken_at=r.id, checked=n)
        prev, n = r.hash, n + 1
    return dict(valid=True, checked=n)


IMMUTABLE = ("predictions", "slips", "slip_events")


def immutability_ddl(dialect):
    if dialect == "sqlite":
        return [f"CREATE TRIGGER IF NOT EXISTS {t}_no_{op.lower()} BEFORE {op} ON {t} BEGIN SELECT RAISE(ABORT, '{t} is append-only'); END"
                for t in IMMUTABLE for op in ("UPDATE", "DELETE")]
    return ["CREATE OR REPLACE FUNCTION fsl_append_only() RETURNS trigger AS $$ BEGIN RAISE EXCEPTION '% is append-only', TG_TABLE_NAME; END; $$ LANGUAGE plpgsql"] + [
        f"CREATE TRIGGER {t}_append_only BEFORE UPDATE OR DELETE ON {t} FOR EACH ROW EXECUTE FUNCTION fsl_append_only()" for t in IMMUTABLE]
