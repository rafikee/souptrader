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


class FakeSnapTrade:
    def __init__(self, by_account, disabled=()):
        self._by_account, self._disabled = by_account, disabled

    def transactions(self, account_id):
        return list(self._by_account[account_id])

    def disabled_connections(self):
        return list(self._disabled)


# The first account is all long-term and has hand-entered rows up to a day.
# The second trades stocks and holds one fund for the long term.
MINE = schwab.Account("Rafik", "acct-1", frozenset("*"), "2025-05-29")
THEIRS = schwab.Account("Sam", "acct-2", frozenset({"VTI"}))


def run(conn, feed, account=MINE, disabled=()):
    return schwab.sync_all(conn, [account], FakeSnapTrade({account.account_id: feed}, disabled))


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
    assert run(conn, FEED) == []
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
    assert conn.execute("SELECT type, date, amount, platform, owner FROM funds").fetchall() == [
        ("CSD", "2026-11-05", 1000, "schwab", "Rafik")]
    assert {row[0] for row in conn.execute("SELECT owner FROM trades")} == {"Rafik"}
    assert conn.execute("SELECT COUNT(*) FROM swings_funding").fetchone()[0] == 0


def test_a_second_run_adds_nothing(conn):
    run(conn, FEED)
    run(conn, FEED)
    assert conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == 3
    assert conn.execute("SELECT COUNT(*) FROM funds").fetchone()[0] == 1


def test_the_same_transaction_under_a_new_id_is_not_added_twice(conn):
    run(conn, FEED)
    renamed = [{**t, "transaction_id": "new-" + t["transaction_id"]} for t in FEED]
    run(conn, renamed)
    assert conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == 3
    assert conn.execute("SELECT COUNT(*) FROM funds").fetchone()[0] == 1


def test_two_equal_buys_on_one_day_are_both_kept(conn):
    twins = [tx("BUY", "2026-12-07", -600, tid="a", units="11", price="54.5"),
             tx("BUY", "2026-12-07", -600, tid="b", units="11", price="54.5")]
    run(conn, twins)
    run(conn, twins)
    assert conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == 2


def test_money_out_is_a_withdrawal(conn):
    run(conn, [tx("TRANSFER", "2026-12-10", -1500, symbol="CASH")])
    assert conn.execute("SELECT type, amount FROM funds").fetchall() == [("CSW", 1500)]


def test_an_unknown_kind_is_reported_and_not_recorded(conn):
    problems = run(conn, [tx("SPLIT", "2026-12-10", 0)])
    assert len(problems) == 1 and "SPLIT" in problems[0]
    assert conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == 0


def test_a_disabled_connection_is_reported(conn):
    problems = run(conn, FEED, disabled=["Schwab"])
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
    run(conn, FEED + [tx("SELL", "2026-12-01", 500, units="9", price="55")])
    summary.rebuild(conn)
    assert {t: conn.execute(f"SELECT * FROM {t}").fetchall() for t in tables} == before


# ── a second person's account ──

SWINGS = [
    tx("BUY", "2025-03-03", -1000, symbol="VTI", units="10", price="100"),      # long-term
    tx("BUY", "2025-03-04", -500, symbol="NOW", units="5", price="100"),
    tx("SELL", "2025-03-10", 600, symbol="NOW", units="5", price="120"),
    tx("DIVIDEND", "2025-03-05", 3, symbol="NOW"),                              # paid in cash
]


def test_only_the_named_stocks_are_long_term(conn):
    assert run(conn, SWINGS, THEIRS) == []
    rows = conn.execute("SELECT symbol, side, category, owner, description FROM trades "
                        "ORDER BY filled_time").fetchall()
    assert rows == [("VTI", "buy", "long_term", "Sam", None),
                    ("NOW", "buy", "short_term", "Sam", None),
                    ("NOW", None, "short_term", "Sam", None),
                    ("NOW", "sell", "short_term", "Sam", None)]


def test_their_trades_count_and_never_touch_the_other_owners_shares(conn):
    # Rafik buys NOW and still holds it. Sam buys and sells NOW in between.
    conn.execute("INSERT INTO trades (id, side, filled_time, amount, qty, platform, category, "
                 "symbol, asset_class, owner) VALUES ('a', 'buy', '2025-03-01', 900, 10, "
                 "'alpaca', 'short_term', 'NOW', 'us_equity', 'Rafik')")
    run(conn, SWINGS, THEIRS)
    assert summary.rebuild(conn) == []
    trips = conn.execute("SELECT owner, status, shares, realized_pnl FROM round_trips "
                         "ORDER BY owner").fetchall()
    assert trips == [("Rafik", "open", 10, 0), ("Sam", "closed", 5, 100)]
    # 100 on the shares, 3 of dividend; the long-term VTI is nowhere.
    assert conn.execute("SELECT realized_profit FROM monthly_summary").fetchall() == [(103,)]


def test_two_accounts_do_not_hide_each_others_rows(conn):
    same = [tx("BUY", "2026-01-05", -100, symbol="VTI", units="1", price="100")]
    schwab.sync_all(conn, [MINE, THEIRS], FakeSnapTrade({"acct-1": same, "acct-2": same}))
    assert conn.execute("SELECT owner FROM trades ORDER BY owner").fetchall() == [
        ("Rafik",), ("Sam",)]


def test_settings_are_read():
    assert schwab.parse_accounts("Rafik|acct-1|*|2025-05-29; Sam|acct-2|VTI+VXUS") == [
        MINE, schwab.Account("Sam", "acct-2", frozenset({"VTI", "VXUS"}))]
    with pytest.raises(ValueError):
        schwab.parse_accounts("Sam|acct-2")


def test_owner_columns_are_added_to_an_old_database():
    old = sqlite3.connect(":memory:")
    old.executescript(SCHEMA.replace(", owner TEXT", ""))
    old.execute("INSERT INTO trades (id, platform) VALUES ('1', 'tda')")
    old.execute("INSERT INTO funds (id, platform) VALUES ('1', 'tda')")
    for _ in range(2):
        schwab.add_owner_columns(old, "Rafik")
    assert old.execute("SELECT owner FROM trades").fetchall() == [("Rafik",)]
    assert old.execute("SELECT owner FROM funds").fetchall() == [("Rafik",)]
    assert "owner" in [row[1] for row in old.execute("PRAGMA table_info(round_trips)")]
