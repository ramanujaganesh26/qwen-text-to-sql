
import sqlite3
import time

from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "employees.db"


def authorize(action, arg1, arg2, db, source):

    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK

    if action == sqlite3.SQLITE_READ:
        if arg1 == "employees":
            return sqlite3.SQLITE_OK

    if action == sqlite3.SQLITE_FUNCTION:

        allowed = {
            "count", "sum", "avg", "min",
            "max", "round", "lower", "upper"
        }

        if (arg2 or "").lower() in allowed:
            return sqlite3.SQLITE_OK

    return sqlite3.SQLITE_DENY


def run_sql(sql):

    conn = sqlite3.connect(
        DB_PATH.as_uri() + "?mode=ro",
        uri=True
    )

    try:

        conn.execute("PRAGMA query_only = ON")

        conn.set_authorizer(authorize)

        deadline = time.monotonic() + 1.0

        conn.set_progress_handler(
            lambda: int(time.monotonic() > deadline),
            1000
        )

        cursor = conn.execute(sql)

        if cursor.description is None:
            raise ValueError("No result set")

        columns = [
            column[0]
            for column in cursor.description
        ]

        rows = cursor.fetchmany(101)

        return {
            "columns": columns,
            "rows": rows[:100],
            "truncated": len(rows) > 100
        }

    finally:

        conn.close()
