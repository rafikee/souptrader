"""schema.sql is a dump of the live database. Some of its tables are created by
the jobs themselves, with CREATE TABLE IF NOT EXISTS. If one of those statements
is edited, the live table does not change, and the code and the database quietly
disagree. These tests fail when that happens.
"""

import sqlite3
from pathlib import Path

import screener_list
import tracker
from src.pnl import runlog, summary

SCHEMA = (Path(__file__).parent.parent / "schema.sql").read_text()


def columns(conn, table):
    return [(name, kind.upper(), notnull, pk)
            for _, name, kind, notnull, _, pk in conn.execute(f"PRAGMA table_info({table})")]


def test_schema_file_loads():
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA)
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"trades", "funds", "swings_funding", "monthly_summary", "quarterly_summary",
            "yearly_summary", "yearly_stock_pnl", "round_trips", "screener_tracker",
            "screener_signals", "screener_list", "screener_runs", "pnl_runs"} <= tables


def test_tables_the_jobs_create_match_the_live_schema():
    live = sqlite3.connect(":memory:")
    live.executescript(SCHEMA)

    made = sqlite3.connect(":memory:")
    made.execute(summary.ROUND_TRIPS_SCHEMA)
    made.execute(runlog.RUNS_SCHEMA)
    tracker.init_tracker_tables(made)
    screener_list.init_tables(made)

    for table in ("round_trips", "pnl_runs", "screener_tracker", "screener_signals",
                  "screener_list", "screener_runs"):
        assert columns(made, table) == columns(live, table), table
