from collections.abc import Iterable

from sqlalchemy import JSON, cast, create_engine, or_, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config import DATABASE_URL

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def _changed(table, excluded, cols: list[str], postgres: bool):
    """True where an incoming row differs from the stored one in any of `cols` (NULL-safe). JSON has no equality
    operator in Postgres, so it is compared as JSONB."""
    def pair(c):
        a, b = table.c[c], excluded[c]
        if postgres and isinstance(table.c[c].type, JSON):
            a, b = cast(a, JSONB), cast(b, JSONB)
        return a.is_distinct_from(b)
    return or_(*[pair(c) for c in cols])


def upsert(table, rows: Iterable[dict], update: bool = True) -> int:
    """Insert rows, updating non-key columns on primary-key conflict (or leaving existing rows alone with
    update=False). Works on SQLite and Postgres.

    A conflicting row is only rewritten when a value actually changed. The refresh job re-stores the same injuries,
    props, snapshots and predictions every tick, and in Postgres each no-op update still writes a new row version,
    WAL and index entries: most of the database's disk writes."""
    rows = list(rows)
    if not rows:
        return 0
    insert = pg_insert if engine.dialect.name == "postgresql" else sqlite_insert
    keys = [c.name for c in table.primary_key.columns]
    chunk = max(1, 30000 // len(rows[0]))  # stay under SQLite's 32,766 bound-parameter limit
    with engine.begin() as conn:
        for i in range(0, len(rows), chunk):
            batch = rows[i : i + chunk]
            stmt = insert(table).values(batch)
            update_cols = {c: stmt.excluded[c] for c in batch[0] if c not in keys}
            if update and update_cols:
                where = _changed(table, stmt.excluded, list(update_cols), engine.dialect.name == "postgresql")
                stmt = stmt.on_conflict_do_update(index_elements=keys, set_=update_cols, where=where)
            else:
                stmt = stmt.on_conflict_do_nothing()
            conn.execute(stmt)
    return len(rows)


def fetch_blob(conn, column, *where) -> bytes | None:
    """One LargeBinary value (a model, the packed history). psycopg asks for results as text by default, and Postgres
    writes bytea as hex in text: two bytes on the wire for every byte stored. Asking for it in binary halves the
    download, and these blobs are most of what the jobs read (Supabase egress)."""
    q = select(column).where(*where)
    if conn.dialect.name != "postgresql":
        return conn.execute(q).scalar()
    compiled = q.compile(dialect=conn.dialect)
    with conn.connection.driver_connection.cursor(binary=True) as cur:
        row = cur.execute(str(compiled), compiled.params).fetchone()
    return bytes(row[0]) if row and row[0] is not None else None
