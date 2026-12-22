"""Initial schema with append-only guards."""
from alembic import op
from fsl.db import IMMUTABLE, Base, immutability_ddl

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    b = op.get_bind(); Base.metadata.create_all(b)
    for q in immutability_ddl(b.dialect.name):
        op.execute(q)


def downgrade():
    b = op.get_bind()
    if b.dialect.name != "sqlite":
        for t in IMMUTABLE:
            op.execute(f"DROP TRIGGER IF EXISTS {t}_append_only ON {t}")
        op.execute("DROP FUNCTION IF EXISTS fsl_append_only()")
    Base.metadata.drop_all(b)
