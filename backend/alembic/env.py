from alembic import context
from fsl.db import Base, make_engine

url = context.config.get_main_option("sqlalchemy.url") or None
if context.is_offline_mode():
    context.configure(url=url, target_metadata=Base.metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    with make_engine(url).connect() as c:
        context.configure(connection=c, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()
