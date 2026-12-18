import sqlite3
from pathlib import Path

import pytest

from src.pnl import schwab, summary

SCHEMA = (Path(__file__).parent.parent / "schema.sql").read_text()


def tx(kind, day, amount, tid=None, symbol="VTI", units="0", price="0", description="x"):
    return {"transaction_id": tid or f"{kind}-{day}-{amount}", "type": kind,
            "date": f"{day}T00:00:00Z", "description": description,
            "instrument": {"symbol": symbol}, "amount": str(amount), "price": price,
            "units": units, "fee": "0"}


class FakeAccount:
    def __init__(self, transactions, disabled=()):
        self._transactions, self._disabled = transactions, disabled

    def transactions(self):
        return list(self._transactions)

    def disabled_connections(self):
        return list(self._disabled)


@pytest.fixture
def conn():
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA)
    yield conn
    conn.close()


FEED = [
    tx("BUY", "2025-05-29", -20.5, units="0.5", price="41"),     # typed in by hand already
    tx("TRANSFER", "2026-11-05", 1000, symbol="CASH"),
    tx("BUY", "2026-11-05", -990, units="10", price="99"),
    tx("DIVIDEND", "2026-11-25", 12.5),
    tx("BUY", "2026-11-25", -12.5, units="0.125", price="100"),
    tx("INTEREST", "2026-11-17", 0.01, symbol="CASH"),
]


def test_rows_look_like_the_ones_typed_in_by_hand(conn):
    assert schwab.sync(conn, FakeAccount(FEED)) == []
    rows = conn.execute(
        "SELECT side, filled_time, amount, qty, price, platform, status, category, symbol, "
        "asset_class, description FROM trades ORDER BY filled_time, asset_class DESC").fetchall()
    assert rows == [
        ("buy", "2026-11-05", 990, 10, 99, "schwab", "filled", "long_term", "VTI",
         "us_equity", None),
        ("buy", "2026-11-25", 12.5, 0.125, 100, "schwab", "filled", "long_term", "VTI",
         "us_equity", "More shares bought with dividend"),
        (None, "2026-11-25", 12.5, None, None, "schwab", None, "long_term", "VTI",
         "dividend", "Dividend that got reinvested"),
    ]
    assert conn.execute("SELECT type, date, amount, platform FROM funds").fetchall() == [
        ("CSD", "2026-11-05", 1000, "schwab")]
    assert conn.execute("SELECT COUNT(*) FROM swings_funding").fetchone()[0] == 0


def test_a_second_run_adds_nothing(conn):
    schwab.sync(conn, FakeAccount(FEED))
    schwab.sync(conn, FakeAccount(FEED))
    assert conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == 3
    assert conn.execute("SELECT COUNT(*) FROM funds").fetchone()[0] == 1


def test_the_same_transaction_under_a_new_id_is_not_added_twice(conn):
    schwab.sync(conn, FakeAccount(FEED))
    renamed = [{**t, "transaction_id": "new-" + t["transaction_id"]} for t in FEED]
    schwab.sync(conn, FakeAccount(renamed))
    assert conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == 3
    assert conn.execute("SELECT COUNT(*) FROM funds").fetchone()[0] == 1


def test_two_equal_buys_on_one_day_are_both_kept(conn):
    twins = [tx("BUY", "2026-12-07", -600, tid="a", units="11", price="54.5"),
             tx("BUY", "2026-12-07", -600, tid="b", units="11", price="54.5")]
    schwab.sync(conn, FakeAccount(twins))
    schwab.sync(conn, FakeAccount(twins))
    assert conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == 2


def test_money_out_is_a_withdrawal(conn):
    schwab.sync(conn, FakeAccount([tx("TRANSFER", "2026-12-10", -1500, symbol="CASH")]))
    assert conn.execute("SELECT type, amount FROM funds").fetchall() == [("CSW", 1500)]


def test_an_unknown_kind_is_reported_and_not_recorded(conn):
    problems = schwab.sync(conn, FakeAccount([tx("SPLIT", "2026-12-10", 0)]))
    assert len(problems) == 1 and "SPLIT" in problems[0]
    assert conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == 0


def test_a_disabled_connection_is_reported(conn):
    problems = schwab.sync(conn, FakeAccount(FEED, disabled=["Schwab"]))
    assert len(problems) == 1 and "Schwab" in problems[0] and "Sign in again" in problems[0]


def test_nothing_reaches_the_tables_the_website_reads(conn):
    conn.execute("INSERT INTO trades (id, side, filled_time, amount, qty, platform, category, "
                 "symbol, asset_class) VALUES ('a', 'buy', '2026-01-05', 100, 1, 'alpaca', "
                 "'short_term', 'NOW', 'us_equity'), ('b', 'sell', '2026-01-06', 110, 1, "
                 "'alpaca', 'short_term', 'NOW', 'us_equity')")
    summary.rebuild(conn)
    tables = ("monthly_summary", "quarterly_summary", "yearly_summary", "yearly_stock_pnl",
              "round_trips")
    before = {t: conn.execute(f"SELECT * FROM {t}").fetchall() for t in tables}
    schwab.sync(conn, FakeAccount(FEED + [tx("SELL", "2026-12-01", 500, units="9", price="55")]))
    summary.rebuild(conn)
    assert {t: conn.execute(f"SELECT * FROM {t}").fetchall() for t in tables} == before
