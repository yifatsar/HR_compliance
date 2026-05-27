from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, URL


def _get_env(name: str, *, default: Optional[str] = None) -> str:
    value = os.environ.get(name, default)
    if value is None or value == "":
        raise ValueError(f"Missing required environment variable: {name}")
    return value


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    host = _get_env("POSTGRES_HOST")
    port = int(_get_env("POSTGRES_PORT"))
    db = _get_env("POSTGRES_DB")
    user = _get_env("POSTGRES_USER")

    # Password is optional for local Postgres.app
    password = os.environ.get("POSTGRES_PASSWORD", "")

    url = URL.create(
        drivername="postgresql+psycopg",
        username=user,
        password=password if password else None,
        host=host,
        port=port,
        database=db,
    )

    return create_engine(url, pool_pre_ping=True)


def run_sql(sql: str) -> pd.DataFrame:
    """
    Run a SQL query and return a pandas DataFrame.

    Note: This function assumes the SQL was already validated elsewhere.
    """

    engine = get_engine()
    with engine.connect() as conn:
        return pd.read_sql_query(text(sql), conn)

