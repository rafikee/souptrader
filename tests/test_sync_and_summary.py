import sqlite3

import pytest

from src.pnl import reconcile, summary, sync


def order(**changes):
    base = {
        "id": "order-1", "status": "filled", "side": "buy", "symbol": "NOW",
        "asset_class": "us_equity", "qty": "69", "filled_qty": "69",
        "filled_avg_price": "144.8662", "filled_at": "2026-08-28T18:18:29.811Z",
        "updated_at": "2026-08-28T18:18:29.9Z", "submitted_at": "2026-08-28T18:18:00Z",
    }
    return {**base, **changes}


class FakeAlpaca:
    def __init__(self, orders=(), activities=(), positions=(), cash="0"):
        self._orders, self._activities, self._positions = orders, activities, positions
        self._cash = cash

    def account(self):
        return {"cash": self._cash}

    def orders(self):
        return list(self._orders)

    def activities(self, activity_types):
        wanted = activity_types.split(",")
        return [a for a in self._activities if a["activity_type"] in wanted]

    def positions(self):
        return list(self._positions)


@pytest.fixture
def conn():
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE trades (id TEXT PRIMARY KEY, side TEXT, filled_time DATETIME, amount, qty,
            price, platform TEXT, status TEXT, category TEXT, symbol TEXT, asset_class TEXT,
            description TEXT);
        CREATE TABLE funds (id TEXT PRIMARY KEY, type TEXT, date DATE, amount, platform TEXT);
        CREATE TABLE swings_funding (id TEXT PRIMARY KEY, flow TEXT, date DATE, amount, platform TEXT);
        CREATE TABLE monthly_summary (month TEXT PRIMARY KEY, realized_profit REAL);
        CREATE TABLE quarterly_summary (quarter TEXT PRIMARY KEY, realized_profit REAL);
        CREATE TABLE yearly_summary (year INTEGER PRIMARY KEY, realized_profit REAL,
            options_profit REAL, total_fees REAL, total_dividends REAL, total_trades_closed INTEGER,
            win_rate REAL, avg_trade_duration REAL, avg_profit_per_trade REAL, avg_position_size REAL,
            simple_avg_return REAL, position_weighted_return REAL, avg_winning_position_size REAL,
            avg_winning_return_pct REAL, avg_losing_position_size REAL, avg_losing_return_pct REAL);
        CREATE TABLE yearly_stock_pnl (ticker TEXT, year INTEGER, profit REAL, PRIMARY KEY (ticker, year));
    """)
    yield conn
    conn.close()


# ── orders ──

def test_filled_order_becomes_a_row():
    row = sync.order_to_row(order())
    assert row["qty"] == 69 and row["price"] == 144.8662
    assert row["amount"] == pytest.approx(9995.7678)
    assert row["filled_time"] == "2026-08-28T18:18:29.811Z"
    assert (row["platform"], row["category"], row["symbol"]) == ("alpaca", "short_term", "NOW")


def test_partly_filled_then_cancelled_order_counts_for_what_filled():
    row = sync.order_to_row(order(status="canceled", side="sell", symbol="ALAB", qty="170",
                                  filled_qty="154", filled_avg_price="177.18",
                                  filled_at="2025-08-06T14:40:03.087Z"))
    assert row["qty"] == 154
    assert row["amount"] == pytest.approx(27285.72)
    assert row["status"] == "canceled"


def test_order_with_nothing_filled_is_skipped():
    assert sync.order_to_row(order(status="canceled", filled_qty="0", filled_avg_price=None)) is None


def test_option_is_stored_under_its_underlying_times_100():
    row = sync.order_to_row(order(symbol="SMCI250124C00038000", asset_class="us_option",
                                  side="sell", qty="3", filled_qty="3", filled_avg_price="2"))
    assert row["symbol"] == "SMCI"
    assert row["amount"] == 600


def test_stock_symbol_with_a_dot_is_left_alone():
    assert sync.order_to_row(order(symbol="BRK.B"))["symbol"] == "BRK.B"


# ── sync ──

ACTIVITIES = [
    {"id": "fee-1", "activity_type": "FEE", "date": "2026-08-28", "net_amount": "-0.01",
     "description": "CAT fee", "status": "executed"},
    {"id": "div-1", "activity_type": "DIV", "date": "2026-06-10", "net_amount": "1.88",
     "symbol": "HL", "description": "Cash DIV", "status": "executed"},
    {"id": "dep-1", "activity_type": "CSD", "date": "2026-04-17", "net_amount": "10000",
     "status": "executed"},
    {"id": "wd-1", "activity_type": "CSW", "date": "2026-11-13", "net_amount": "-3000",
     "status": "executed"},
    # Alpaca has one old transfer with no status. It has never been loaded; keep it that way.
    {"id": "dep-old", "activity_type": "CSD", "date": "2020-01-15", "net_amount": "-500",
     "status": None},
]


def test_sync_adds_everything_once(conn):
    alpaca = FakeAlpaca(orders=[order()], activities=ACTIVITIES)
    first = sync.sync(conn, alpaca)
    assert first == {"fills": 1, "fees": 1, "income": 1, "funds": 2, "swings": 2, "updated": 0}

    assert conn.execute("SELECT amount, asset_class FROM trades WHERE id = 'fee-1'").fetchone() == (0.01, "fee")
    assert conn.execute("SELECT amount, symbol, asset_class, category FROM trades WHERE id = 'div-1'"
                        ).fetchone() == (1.88, "HL", "dividend", "short_term")
    assert conn.execute("SELECT id, type, date, amount, platform FROM funds ORDER BY id").fetchall() == [
        ("dep-1", "CSD", "2026-04-17", 10000, "alpaca"), ("wd-1", "CSW", "2026-11-13", 3000, "alpaca")]
    assert conn.execute("SELECT id, flow, date, amount, platform FROM swings_funding ORDER BY id"
                        ).fetchall() == [
        ("dep-1", "in", "2026-04-17", 10000, "alpaca"), ("wd-1", "out", "2026-11-13", 3000, "alpaca")]

    second = sync.sync(conn, alpaca)
    assert set(second.values()) == {0}


def test_sync_leaves_existing_rows_alone(conn):
    conn.execute("INSERT INTO trades (id, qty, price, amount, platform, category, status) "
                 "VALUES ('order-1', 69, 1.0, 69.0, 'alpaca', 'long_term', 'filled')")
    sync.sync(conn, FakeAlpaca(orders=[order()]))
    # Same quantity as Alpaca reports, so a hand-edited price and category survive.
    assert conn.execute("SELECT price, category FROM trades").fetchone() == (1.0, "long_term")


def test_order_that_fills_further_is_updated(conn):
    sync.sync(conn, FakeAlpaca(orders=[order(status="partially_filled", filled_qty="20",
                                             filled_at=None)]))
    assert conn.execute("SELECT qty, status FROM trades").fetchone() == (20, "partially_filled")
    sync.sync(conn, FakeAlpaca(orders=[order()]))
    assert conn.execute("SELECT qty, status, filled_time FROM trades").fetchall() == [
        (69, "filled", "2026-08-28T18:18:29.811Z")]


# ── summaries ──

def trade(id, side, when, qty, amount, symbol="ABC", asset_class="us_equity", category="short_term"):
    return {"id": id, "side": side, "filled_time": when, "qty": qty, "amount": amount,
            "symbol": symbol, "asset_class": asset_class, "category": category, "platform": "alpaca"}


ROWS = [
    trade("1", "buy", "2025-01-06T15:00:00Z", 100, 1000.0),
    trade("2", "sell", "2025-01-20T15:00:00Z", 50, 600.0),          # +100 in January
    trade("3", "sell", "2025-02-03T15:00:00Z", 50, 450.0),          # -50 in February, trade +50
    trade("4", "sell", "2025-02-04T15:00:00Z", 1, 200.0, "SMCI", "us_option"),   # +200
    trade("5", "buy", "2025-02-05T15:00:00Z", 1, 50.0, "SMCI", "us_option"),     # -50
    trade("6", None, "2025-02-05", None, 0.5, None, "fee", None),                # -0.50
    trade("7", None, "2025-02-06", None, 2.0, "ABC", "dividend"),                # +2
    trade("8", "buy", "2025-02-07", 10, 5000.0, "VTI", category="long_term"),    # investing: ignored
    trade("9", None, "2025-02-07", None, 99.0, "VTI", "dividend", "long_term"),  # ignored
]


def test_build_totals():
    result = summary.build(ROWS)
    assert result["problems"] == []
    assert result["monthly"] == {"2025-01": 100.0, "2025-02": 101.5}
    assert result["quarterly"] == {"2025-Q1": 201.5}
    (year,) = result["yearly"]
    assert year["realized_profit"] == 201.5
    assert (year["options_profit"], year["total_fees"], year["total_dividends"]) == (150.0, -0.5, 2.0)
    assert year["total_trades_closed"] == 1 and year["win_rate"] == 100.0
    assert year["avg_position_size"] == 1000.0 and year["avg_winning_return_pct"] == 5.0
    assert year["avg_trade_duration"] == 28
    assert result["stock_pnl"] == {("ABC", 2025): 50.0}


def test_rebuild_replaces_old_numbers(conn):
    conn.execute("INSERT INTO monthly_summary VALUES ('1999-01', 123.45)")   # stale, must vanish
    for r in ROWS:
        conn.execute("INSERT INTO trades (id, side, filled_time, qty, amount, symbol, asset_class, "
                     "category, platform) VALUES (:id, :side, :filled_time, :qty, :amount, :symbol, "
                     ":asset_class, :category, :platform)", r)
    assert summary.rebuild(conn) == []
    assert conn.execute("SELECT * FROM monthly_summary ORDER BY month").fetchall() == [
        ("2025-01", 100.0), ("2025-02", 101.5)]
    assert conn.execute("SELECT symbol, status, opened, closed, shares, shares_open, cost, proceeds, "
                        "realized_pnl, return_pct, days_held, buys, sells FROM round_trips").fetchall() == [
        ("ABC", "closed", "2025-01-06", "2025-02-03", 100.0, 0.0, 1000.0, 1050.0, 50.0, 5.0, 28, 1, 2)]
    summary.rebuild(conn)   # a second run gives the same table, not a doubled one
    assert conn.execute("SELECT COUNT(*) FROM round_trips").fetchone() == (1,)


# ── position check ──

def test_positions_match(conn):
    conn.executemany("INSERT INTO trades (id, side, qty, symbol, asset_class, platform) VALUES (?,?,?,?,?,?)", [
        ("a", "buy", 112, "MOD", "us_equity", "alpaca"),
        ("b", "basis_adjustment", 0, "MOD", "us_equity", "alpaca"),
        ("c", "buy", 49.97328, "THRM", "us_equity", "alpaca"),
        ("d", "buy", 170, "ALAB", "us_equity", "alpaca"),
        ("e", "sell", 170, "ALAB", "us_equity", "alpaca"),
        ("f", "buy", 5, "VTI", "us_equity", "schwab"),          # another broker: not compared
        ("g", "sell", 3, "SMCI", "us_option", "alpaca"),        # options: not compared
    ])
    alpaca = FakeAlpaca(positions=[
        {"symbol": "MOD", "qty": "112", "asset_class": "us_equity"},
        {"symbol": "THRM", "qty": "49.97328", "asset_class": "us_equity"},
    ])
    assert reconcile.check(conn, alpaca) == []


def test_position_differences_are_named(conn):
    conn.execute("INSERT INTO trades (id, side, qty, symbol, asset_class, platform) "
                 "VALUES ('a', 'buy', 154, 'ALAB', 'us_equity', 'alpaca')")
    alpaca = FakeAlpaca(positions=[{"symbol": "THRM", "qty": "49.97328", "asset_class": "us_equity"}])
    assert reconcile.check(conn, alpaca) == [
        "ALAB: database has 154 shares, Alpaca has 0",
        "THRM: database has 0 shares, Alpaca has 49.9733",
    ]


# ── cash check ──

@pytest.fixture
def cash_conn(conn):
    """Rows that add up to 10000 - 3000 - 1000 + 1200 + 200 - 0.50 + 2 = 7401.50."""
    conn.executemany("INSERT INTO funds (id, type, date, amount, platform) VALUES (?,?,?,?,?)", [
        ("dep", "CSD", "2025-01-02", 10000, "alpaca"),
        ("wd", "CSW", "2025-03-01", 3000, "alpaca"),
        ("old", "CSD", "2019-01-02", 777, "schwab"),                       # another broker
    ])
    conn.executemany("INSERT INTO trades (id, side, filled_time, amount, qty, symbol, asset_class, "
                     "platform) VALUES (?,?,?,?,?,?,?,?)", [
        ("1", "buy", "2025-01-06T15:00:00Z", 1000.0, 100, "ABC", "us_equity", "alpaca"),
        ("2", "sell", "2025-01-20T15:00:00Z", 1200.0, 100, "ABC", "us_equity", "alpaca"),
        ("3", "sell", "2025-02-04T15:00:00Z", 200.0, 1, "SMCI", "us_option", "alpaca"),
        ("4", None, "2025-02-05", 0.5, None, None, "fee", "alpaca"),
        ("5", None, "2025-02-06", 2.0, None, "ABC", "dividend", "alpaca"),
        ("6", "buy", "2025-02-07", 5000.0, 10, "VTI", "us_equity", "schwab"),   # another broker
        # A spin-off entered by hand moves shares and cost, not cash.
        ("manual-20250301-spinoff-XYZ", "buy", "2025-03-01", 400.0, 9, "XYZ", "us_equity", "alpaca"),
        ("manual-20250301-spinoff-ABC", "basis_adjustment", "2025-03-01", -400.0, 0, "ABC",
         "us_equity", "alpaca"),
    ])
    return conn


def test_cash_adds_up(cash_conn):
    assert reconcile.database_cash(cash_conn) == pytest.approx(7401.50)
    assert reconcile.check_cash(cash_conn, FakeAlpaca(cash="7401.50")) == []
    assert reconcile.check_cash(cash_conn, FakeAlpaca(cash="7400.75")) == []     # within a dollar


def test_cash_difference_is_reported(cash_conn):
    assert reconcile.check_cash(cash_conn, FakeAlpaca(cash="7351.50")) == [
        "the database adds up to $7,401.50, Alpaca has $7,351.50, a difference of $+50.00"]
    assert len(reconcile.check_cash(cash_conn, FakeAlpaca(cash="7410"))) == 1


def test_manual_cash_row_counts(cash_conn):
    cash_conn.execute("INSERT INTO trades (id, side, filled_time, amount, qty, symbol, asset_class, "
                      "platform) VALUES ('manual-cash-20250401-merger-XYZ', 'sell', '2025-04-01', "
                      "450.0, 9, 'XYZ', 'us_equity', 'alpaca')")
    assert reconcile.database_cash(cash_conn) == pytest.approx(7851.50)


def test_fees_not_listed_yet_are_allowed_after_a_sell(cash_conn):
    from datetime import date
    cash_conn.execute("INSERT INTO trades (id, side, filled_time, amount, qty, symbol, asset_class, "
                      "platform) VALUES ('7', 'sell', '2025-06-02T15:00:00Z', 100000.0, 50, 'ABC', "
                      "'us_equity', 'alpaca')")
    alpaca = FakeAlpaca(cash="107396.50")     # 5.00 lower than the database: fees already taken
    assert reconcile.check_cash(cash_conn, alpaca, today=date(2025, 6, 3)) == []
    # The allowance is only for the database being higher, and only for a few days.
    assert len(reconcile.check_cash(cash_conn, FakeAlpaca(cash="107406.50"), today=date(2025, 6, 3))) == 1
    assert len(reconcile.check_cash(cash_conn, alpaca, today=date(2025, 6, 20))) == 1
