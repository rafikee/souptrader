"""The website's pages, rendered against a database built from schema.sql."""

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.pnl import runlog

SCHEMA = (Path(__file__).parent.parent / "schema.sql").read_text()


def trip(conn, symbol, closed, pnl, status="closed", opened="2026-01-05"):
    conn.execute(
        "INSERT INTO round_trips (symbol, status, opened, closed, shares, shares_open, cost, "
        "open_cost, proceeds, realized_pnl, return_pct, days_held, buys, sells, platform) "
        "VALUES (?, ?, ?, ?, 10, ?, 1000, ?, ?, ?, ?, 3, 1, 1, 'alpaca')",
        (symbol, status, opened, closed, 10 if status == "open" else 0,
         1000 if status == "open" else 0, 1000 + pnl, pnl, pnl / 10))


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "souptrader.db"
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO monthly_summary VALUES (?, ?)",
                     [("2025-11", 100.0), ("2025-12", -40.0), ("2026-01", 250.5), ("2026-03", -0.4)])
    conn.executemany("INSERT INTO quarterly_summary VALUES (?, ?)",
                     [("2025-Q4", 60.0), ("2026-Q1", 250.1)])
    for year, profit, trades in ((2025, 60.0, 1), (2026, 250.1, 2)):
        conn.execute(
            "INSERT INTO yearly_summary VALUES (?, ?, 0, -1.5, 2, ?, 50, 3, 10, 1000, 1, 1, 1000, 5, 1000, -5)",
            (year, profit, trades))
    trip(conn, "OLD", "2025-12-10", 60.0, opened="2025-11-03")
    trip(conn, "WIN", "2026-01-20", 300.0)
    trip(conn, "LOSE", "2026-01-22", -49.5)
    trip(conn, "HELD", None, 0.0, status="open")
    conn.commit()
    monkeypatch.setenv("SOUPTRADER_DB", str(path))
    yield conn
    conn.close()


@pytest.fixture
def client():
    import app
    return app.app.test_client()


def page(client, url):
    response = client.get(url)
    assert response.status_code == 200
    return response.get_data(as_text=True)


def test_latest_year_is_the_default_and_shows_stored_figures(db, client):
    html = page(client, "/")
    assert "Realized P&amp;L · 2026" in html and "+$250.10" in html
    assert "WIN" in html and "LOSE" in html
    assert "OLD" not in html                        # closed in 2025
    assert "2 trades" in html and "+$250.50" in html  # net of the two rows listed
    assert "-0.40" in html                          # a month under a dollar keeps its cents


def test_open_trades_are_never_shown(db, client):
    for url in ("/", "/?period=all"):
        assert "HELD" not in page(client, url)
    # Asking for it by name finds nothing either (the page only echoes the name typed).
    assert "0 trades in HELD" in page(client, "/?period=all&symbol=HELD")


def test_running_total_adds_up_the_stored_months(db):
    from pages import pnl
    conn = sqlite3.connect(":memory:")
    points = pnl._running_total(["2026-01", "2026-02", "2026-03"],
                                {"2026-01": 250.5, "2026-03": -0.4}, "Start of 2026")
    assert [p["total"] for p in points] == [0.0, 250.5, 250.5, 250.1]
    conn.close()


def test_all_time_adds_the_years_and_lists_every_closed_trade(db, client):
    html = page(client, "/?period=all")
    assert "+$310.10" in html                       # 60.00 + 250.10
    assert "OLD" in html and "3 trades" in html and "Year by year" in html


def test_symbol_filter_and_bad_input(db, client):
    html = page(client, "/?symbol=win")
    assert "1 trade in WIN" in html and "LOSE</span><span class=\"sub narrow\">" not in html
    for url in ("/?period=1999", "/?period=x&sort=;drop&page=-3&symbol=%27%22%3Cb%3E", "/?page=999"):
        assert "Realized P&amp;L · 2026" in page(client, url)


def test_updated_line(db, client):
    assert "Updated" not in page(client, "/")       # the job has not recorded a run yet
    runlog.record(db, [], [], [])
    assert "Positions and cash match Alpaca" in page(client, "/")
    runlog.record(db, ["MOD: database has 1 shares, Alpaca has 2"], [], [])
    assert "found a difference (positions)" in page(client, "/")


def test_updated_line_says_when_the_job_has_stopped_running(db, client):
    runlog.record(db, [], [], [], now=datetime.now(timezone.utc) - timedelta(days=3))
    assert "has not finished since" in page(client, "/")


def test_run_record(db):
    when = datetime(2026, 12, 3, 9, 0, 5, tzinfo=timezone.utc)
    runlog.record(db, [], ["cash is off"], ["a sell"], now=when)
    assert db.execute("SELECT * FROM pnl_runs").fetchall() == [
        ("2026-12-03T09:00:05Z", "needs a look", 1, 0, 0, "cash is off\na sell")]


def test_empty_database_and_missing_database(db, client, monkeypatch, tmp_path):
    for table in ("monthly_summary", "yearly_summary"):
        db.execute(f"DELETE FROM {table}")
    db.commit()
    assert "no trading history" in page(client, "/")
    monkeypatch.setenv("SOUPTRADER_DB", str(tmp_path / "nothing.db"))
    assert client.get("/").status_code == 503


def test_screener_page_and_old_url(db, client):
    db.execute("INSERT INTO screener_runs VALUES ('2026-12-02', 'v2', 'UPTREND', NULL)")
    db.execute("INSERT INTO screener_list (run_date, screener_version, ticker, company, score, "
               "price, change, sharia) VALUES ('2026-12-02', 'v2', 'GOOD', 'Good Co', 80, 10, 0.01, 'COMPLIANT'), "
               "('2026-12-02', 'v2', 'BEST', 'Best Co', 60, 10, 0.01, 'COMPLIANT'), "
               "('2026-12-02', 'v2', 'FRESH', 'Fresh Co', 90, 10, 0.01, 'UNKNOWN'), "
               "('2026-12-02', 'v2', 'BAD', 'Bad Co', 70, 10, -0.01, 'FAILED')")
    db.execute("INSERT INTO screener_signals (ticker, screener_version, signal_date, entry_date, "
               "entry_price, exit_signal_date) VALUES ('GOOD', 'v2', '2026-12-01', '2026-12-02', 8, NULL), "
               "('BEST', 'v2', '2026-12-01', '2026-12-02', 5, NULL), "
               "('FRESH', 'v2', '2026-12-02', NULL, NULL, NULL), "
               "('GONE', 'v2', '2026-11-20', '2026-11-21', 20, '2026-12-02')")
    db.executemany("INSERT INTO screener_tracker VALUES (?, '2026-12-02', ?, ?, 'v2')",
                   [("GOOD", 10, 80), ("BEST", 10, 60), ("GONE", 19, 40)])
    db.commit()
    html = page(client, "/screener")
    assert "Bad Co" not in html and "+$2,500" in html and "+$10,000" in html
    # One row per stock, the position that made the most first, no position last.
    order = [html.index(f'<span class="sym">{t}</span>') for t in ("BEST", "GOOD", "GONE", "FRESH")]
    assert order == sorted(order)
    assert "Sells at next open" in html and "Buys at next open" in html
    assert html.count('<span class="sym">GOOD</span>') == 1
    assert "Bad Co" in page(client, "/screener?failed=1")
    assert client.get("/screener-performance").status_code == 301


def test_swing_page_before_the_bot_starts(db, client):
    html = page(client, "/swing")
    assert "has not started trading yet" in html and 'href="/swing"' in html


def test_swing_page_shows_live_trades_only(db, client):
    db.executescript("""
        CREATE TABLE swing_meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE swing_trades (id INTEGER PRIMARY KEY, symbol TEXT, status TEXT, buy_date TEXT, buy_cid TEXT, buy_order_id TEXT, qty REAL,
          buy_px REAL, stop_px REAL, stop_cid TEXT, stop_order_id TEXT, sell_date TEXT, sell_cid TEXT, sell_order_id TEXT, sell_px REAL, exit TEXT, mode TEXT);
        CREATE TABLE swing_ledger (date TEXT PRIMARY KEY, cash REAL, value REAL, size REAL, open_trades INTEGER, pool_n INTEGER);
        INSERT INTO swing_meta VALUES ('launched', '"2026-12-21"'), ('start_value', '20000.0');
        INSERT INTO swing_trades (symbol, status, buy_date, qty, buy_px, stop_px, sell_date, sell_px, exit, mode) VALUES
          ('WINR', 'closed', '2026-12-21', 10, 100, 80, '2027-01-15', 150, 'sell', 'live'),
          ('OPEN', 'open', '2027-01-05', 20, 50, 40, NULL, NULL, NULL, 'live'),
          ('DRYX', 'closed', '2026-12-21', 10, 100, 80, '2027-01-02', 90, 'sell', 'dry');
        INSERT INTO swing_ledger VALUES ('2027-01-15', 19500, 20600, 2000, 1, 120);
    """)
    db.commit()
    html = page(client, "/swing")
    assert "WINR" in html and "OPEN" in html and "DRYX" not in html
    assert "+$500.00" in html and "+$600.00" in html
    assert "stop" not in html.lower()               # trades and P&L only, never the rules
