import os
import sqlite3

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def connect():
    """A read-only connection. Called on each request, never at import."""
    path = os.getenv("SOUPTRADER_DB") or os.path.join(PROJECT_ROOT, "data", "souptrader.db")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn
