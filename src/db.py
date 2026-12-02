import sqlite3
from pathlib import Path

import pandas as pd

from src.config import DAILY_SALES_SQL, DB_PATH, SCHEMA_SQL


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_schema(conn: sqlite3.Connection, schema_path: Path = SCHEMA_SQL) -> None:
    conn.executescript(schema_path.read_text(encoding="utf-8"))
    conn.commit()


def load_daily_sales(
    db_path: Path = DB_PATH,
    query_path: Path = DAILY_SALES_SQL,
) -> pd.DataFrame:
    query = query_path.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(query, conn)
    df["order_date"] = pd.to_datetime(df["order_date"])
    return df.sort_values("order_date").reset_index(drop=True)


def run_sql_eda(
    db_path: Path = DB_PATH,
    sql_path: Path = None,
) -> list[tuple[str, pd.DataFrame]]:
    raw = sql_path.read_text(encoding="utf-8")
    statements = [s.strip() for s in raw.split(";") if s.strip()]
    results: list[tuple[str, pd.DataFrame]] = []
    with get_connection(db_path) as conn:
        for stmt in statements:
            lines = [ln for ln in stmt.splitlines() if ln.strip()]
            title = lines[0].lstrip("- ").strip() if lines and lines[0].startswith("--") else "Query"
            df = pd.read_sql_query(stmt, conn)
            results.append((title, df))
    return results
