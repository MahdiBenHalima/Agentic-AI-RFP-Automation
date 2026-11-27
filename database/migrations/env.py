
from logging.config import fileConfig

from sqlalchemy import engine_from_config, pool
from alembic import context

from database.connection import Base, DATABASE_URL
import database.models  # Enregistre les modèles dans Base.metadata


config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Important : conserver les métadonnées SQLAlchemy.
target_metadata = Base.metadata

# Ne gérer que les tables métier Example Company.
# Les tables existantes du RAG doivent rester intactes.
MANAGED_TABLES = {
    "tenders",
    "tender_requirements",
    "tender_sources",
    "tender_processing_events",
}


def include_name(name, type_, parent_names):
    if type_ == "table":
        return name in MANAGED_TABLES
    return True


# Fournir l'URL à Alembic, en échappant les %
# pour le parseur de configuration.
config.set_main_option(
    "sqlalchemy.url",
    DATABASE_URL.replace("%", "%%")
)


def run_migrations_offline() -> None:
    """Exécuter les migrations sans connexion directe."""

    context.configure(
        url=DATABASE_URL,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_name=include_name,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Exécuter les migrations avec PostgreSQL."""

    connectable = engine_from_config(
        config.get_section(
            config.config_ini_section, {}
        ),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            include_name=include_name,
            compare_type=True,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
