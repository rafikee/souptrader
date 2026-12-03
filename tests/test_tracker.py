import sqlite3

import pytest

import tracker


@pytest.fixture
def conn():
    conn = sqlite3.connect(":memory:")
    tracker.init_tracker_tables(conn)
    yield conn
    conn.close()


def prices(table):
    """A price lookup like tracker.alpaca_opens returns, over fixed data."""
    def fetch(tickers, start_date):
        return {t: [bar for bar in table.get(t, []) if bar[0] >= start_date] for t in tickers}
    return fetch


def signal(conn, ticker, signal_date, entry=None, exit_signal_date=None):
    conn.execute(
        "INSERT INTO screener_signals (ticker, screener_version, signal_date, entry_date, "
        "entry_price, exit_signal_date) VALUES (?, 'v2', ?, ?, ?, ?)",
        (ticker, signal_date, entry and entry[0], entry and entry[1], exit_signal_date))


DAYS = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08",
        "2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14"]


def test_stock_that_stopped_trading_is_reported(conn):
    signal(conn, "LIVE", "2026-12-01", entry=("2026-12-02", 10.0))
    signal(conn, "GONE", "2026-12-01", entry=("2026-12-02", 20.0), exit_signal_date="2026-12-03")
    table = {"LIVE": [(d, 10.0) for d in DAYS],
             "GONE": [(d, 20.0) for d in DAYS[:3]]}      # last price on 2026-12-03
    stale = tracker.fill_pending(conn, "v2", prices(table))
    assert len(stale) == 1
    assert stale[0].startswith("GONE (waiting to be sold): no price since 2026-12-03.")


def test_a_few_days_without_a_price_is_not_reported(conn):
    signal(conn, "LIVE", "2026-12-01", entry=("2026-12-02", 10.0))
    signal(conn, "HALT", "2026-12-01", entry=("2026-12-02", 20.0))
    table = {"LIVE": [(d, 10.0) for d in DAYS[:6]],      # market open through 2026-12-08
             "HALT": [(d, 20.0) for d in DAYS[:3]]}      # halted since 2026-12-03: 5 days
    assert tracker.fill_pending(conn, "v2", prices(table)) == []


def test_stock_listed_today_is_not_stale_for_having_no_price_yet(conn):
    signal(conn, "LIVE", "2026-12-01", entry=("2026-12-02", 10.0))
    signal(conn, "NEWB", "2026-12-14")
    table = {"LIVE": [(d, 10.0) for d in DAYS]}
    assert tracker.fill_pending(conn, "v2", prices(table)) == []


def test_update_tracker_records_the_list_and_then_fails(tmp_path):
    db = str(tmp_path / "t.db")
    conn = sqlite3.connect(db)
    tracker.init_tracker_tables(conn)
    signal(conn, "LIVE", "2026-12-01", entry=("2026-12-02", 10.0))
    signal(conn, "GONE", "2026-12-01", entry=("2026-12-02", 20.0))
    conn.commit()
    conn.close()
    table = {"LIVE": [(d, 10.0) for d in DAYS], "GONE": [(d, 20.0) for d in DAYS[:2]]}
    listed = [{"ticker": "LIVE", "price": 10.0, "score": 80}, {"ticker": "GONE", "price": 20.0, "score": 70}]
    with pytest.raises(RuntimeError, match="GONE"):
        tracker.update_tracker(listed, "v2", "2026-12-14", prices(table), db_path=db)
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM screener_tracker WHERE date = '2026-12-14'").fetchone() == (2,)
    conn.close()
