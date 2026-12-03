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


def one(conn, ticker):
    return conn.execute("SELECT entry_price, exit_signal_date, exit_date, exit_price, return_pct "
                        "FROM screener_signals WHERE ticker = ?", (ticker,)).fetchall()


def test_stock_that_stopped_trading_is_sold_at_its_last_price(conn):
    signal(conn, "LIVE", "2026-12-01", entry=("2026-12-02", 10.0))
    signal(conn, "GONE", "2026-12-01", entry=("2026-12-02", 20.0), exit_signal_date="2026-12-03")
    table = {"LIVE": [(d, 10.0) for d in DAYS],
             "GONE": [("2026-12-01", 19.0), ("2026-12-02", 20.0), ("2026-12-03", 23.0)]}
    closed = tracker.fill_pending(conn, "v2", prices(table))
    assert closed == ["GONE: no price since 2026-12-03, so it has stopped trading under that "
                      "symbol. Sold at its last price, 23.0 on 2026-12-03."]
    assert one(conn, "GONE") == [(20.0, "2026-12-03", "2026-12-03", 23.0, 15.0)]
    assert one(conn, "LIVE") == [(10.0, None, None, None, None)]


def test_renamed_stock_with_no_history_left_sells_at_its_last_listed_price(conn):
    signal(conn, "LIVE", "2026-12-01", entry=("2026-12-02", 10.0))
    signal(conn, "OLDN", "2026-12-01", entry=("2026-12-02", 20.0), exit_signal_date="2026-12-04")
    conn.executemany("INSERT INTO screener_tracker VALUES (?, ?, ?, 50, 'v2')", [
        ("OLDN", "2026-12-01", 19.5), ("OLDN", "2026-12-03", 22.0)])
    table = {"LIVE": [(d, 10.0) for d in DAYS]}          # Alpaca has nothing at all for OLDN
    closed = tracker.fill_pending(conn, "v2", prices(table))
    assert len(closed) == 1 and "22.0 on 2026-12-03" in closed[0]
    assert one(conn, "OLDN") == [(20.0, "2026-12-04", "2026-12-03", 22.0, 10.0)]


def test_stock_that_stopped_trading_before_it_was_bought_is_dropped(conn):
    signal(conn, "LIVE", "2026-12-01", entry=("2026-12-02", 10.0))
    signal(conn, "NEVR", "2026-12-01")
    table = {"LIVE": [(d, 10.0) for d in DAYS], "NEVR": [("2026-12-01", 5.0)]}
    closed = tracker.fill_pending(conn, "v2", prices(table))
    assert len(closed) == 1 and closed[0].startswith("NEVR:")
    assert one(conn, "NEVR") == []


def test_a_few_days_without_a_price_keeps_waiting(conn):
    signal(conn, "LIVE", "2026-12-01", entry=("2026-12-02", 10.0))
    signal(conn, "HALT", "2026-12-01", entry=("2026-12-02", 20.0), exit_signal_date="2026-12-03")
    table = {"LIVE": [(d, 10.0) for d in DAYS[:6]],      # market open through 2026-12-08
             "HALT": [(d, 20.0) for d in DAYS[:3]]}      # halted since 2026-12-03: 5 days
    assert tracker.fill_pending(conn, "v2", prices(table)) == []
    assert one(conn, "HALT") == [(20.0, "2026-12-03", None, None, None)]


def test_held_stock_is_never_closed_for_one_night_of_missing_prices(conn):
    """A long-held stock that is still on the list, on a night Alpaca returns
    nothing for it, must be left alone."""
    signal(conn, "LIVE", "2026-12-01", entry=("2026-12-02", 10.0))
    signal(conn, "HELD", "2026-12-01", entry=("2026-12-02", 20.0))
    conn.execute("INSERT INTO screener_tracker VALUES ('HELD', '2026-12-14', 30.0, 50, 'v2')")
    table = {"LIVE": [(d, 10.0) for d in DAYS]}
    assert tracker.fill_pending(conn, "v2", prices(table)) == []
    assert one(conn, "HELD") == [(20.0, None, None, None, None)]


def test_stock_listed_today_is_not_stale_for_having_no_price_yet(conn):
    signal(conn, "LIVE", "2026-12-01", entry=("2026-12-02", 10.0))
    signal(conn, "NEWB", "2026-12-14")
    table = {"LIVE": [(d, 10.0) for d in DAYS]}
    assert tracker.fill_pending(conn, "v2", prices(table)) == []
    assert len(one(conn, "NEWB")) == 1


# ── an evening at a time ──
#
# These run the tracker the way the screener does: once per evening, with only
# the prices that exist by that evening.

D1, D2, D3, D4, D5 = DAYS[:5]


class Market:
    """A database plus a table of opening prices, stepped one evening at a time."""

    def __init__(self, tmp_path, opens):
        self.db = str(tmp_path / "tracker.db")
        self.opens = opens              # {ticker: {day: open}}
        self.broken = False

    def evening(self, day, tickers):
        def fetch(wanted, start_date):
            if self.broken:
                raise ConnectionError("no prices tonight")
            return {t: sorted((d, o) for d, o in self.opens.get(t, {}).items()
                              if start_date <= d <= day) for t in wanted}
        listed = [{"ticker": t, "price": 1.0, "score": 50} for t in tickers]
        tracker.update_tracker(listed, "v2", day, fetch, db_path=self.db)

    def signals(self):
        conn = sqlite3.connect(self.db)
        try:
            return conn.execute(
                "SELECT ticker, signal_date, entry_date, entry_price, exit_signal_date, exit_date, "
                "exit_price, return_pct FROM screener_signals ORDER BY id").fetchall()
        finally:
            conn.close()


@pytest.fixture
def market(tmp_path):
    flat = {d: 10.0 for d in DAYS}
    return Market(tmp_path, {
        "AAA": {D1: 100.0, D2: 102.0, D3: 104.0, D4: 110.0, D5: 111.0},
        "BBB": dict(flat),
    })


def test_bought_at_the_next_open_and_sold_at_the_next_open(market):
    market.evening(D1, ["AAA", "BBB"])
    assert market.signals()[0] == ("AAA", D1, None, None, None, None, None, None)   # not bought yet

    market.evening(D2, ["AAA", "BBB"])
    assert market.signals()[0] == ("AAA", D1, D2, 102.0, None, None, None, None)    # bought at D2's open

    market.evening(D3, ["BBB"])                                                     # AAA drops off
    assert market.signals()[0] == ("AAA", D1, D2, 102.0, D3, None, None, None)      # not sold yet

    market.evening(D4, ["BBB"])
    assert market.signals()[0] == ("AAA", D1, D2, 102.0, D3, D4, 110.0, 7.84)       # sold at D4's open


def test_stock_that_leaves_before_it_was_bought_is_no_trade(market):
    market.evening(D1, ["AAA", "BBB"])
    market.evening(D1, ["BBB"])              # a rerun for the same day no longer lists AAA
    assert [s[0] for s in market.signals()] == ["BBB"]


def test_stock_that_drops_and_comes_back_is_sold_and_bought_again(market):
    market.evening(D1, ["AAA"])
    market.evening(D2, ["AAA"])
    market.evening(D3, [])                   # drops
    market.evening(D4, ["AAA"])              # back the next evening
    market.evening(D5, ["AAA"])
    assert market.signals() == [
        ("AAA", D1, D2, 102.0, D3, D4, 110.0, 7.84),
        ("AAA", D4, D5, 111.0, None, None, None, None),
    ]


def test_running_twice_for_the_same_day_changes_nothing(market):
    market.evening(D1, ["AAA", "BBB"])
    market.evening(D2, ["AAA", "BBB"])
    once = market.signals()
    market.evening(D2, ["AAA", "BBB"])
    assert market.signals() == once


def test_second_run_that_finds_the_stock_takes_back_the_sell(market):
    market.evening(D1, ["AAA", "BBB"])
    market.evening(D2, ["AAA", "BBB"])
    market.evening(D3, ["BBB"])              # the first run missed AAA
    market.evening(D3, ["AAA", "BBB"])       # the second one has it
    assert market.signals()[0] == ("AAA", D1, D2, 102.0, None, None, None, None)


def test_with_no_new_price_buys_and_sells_keep_waiting(market):
    market.evening(D1, ["AAA", "BBB"])
    market.evening(D1, ["AAA", "BBB"])       # a holiday run: the last trading day is still D1
    assert market.signals()[0] == ("AAA", D1, None, None, None, None, None, None)

    market.evening(D2, ["AAA", "BBB"])
    market.evening(D3, ["BBB"])
    market.evening(D3, ["BBB"])              # again no new price: the sell waits
    assert market.signals()[0][4:] == (D3, None, None, None)


def test_empty_list_sells_everything(market):
    market.evening(D1, ["AAA", "BBB"])
    market.evening(D2, ["AAA", "BBB"])
    market.evening(D3, [])
    assert [s[4] for s in market.signals()] == [D3, D3]
    market.evening(D4, [])
    assert [(s[0], s[5], s[6]) for s in market.signals()] == [("AAA", D4, 110.0), ("BBB", D4, 10.0)]


def test_split_while_held_restates_the_entry_price(market):
    market.evening(D1, ["AAA"])
    market.evening(D2, ["AAA"])
    assert market.signals()[0][3] == 102.0
    # A 2-for-1 split on D3: Alpaca now reports every earlier price halved.
    market.opens["AAA"] = {D1: 50.0, D2: 51.0, D3: 52.0, D4: 55.0, D5: 55.5}
    market.evening(D3, [])
    market.evening(D4, [])
    assert market.signals() == [("AAA", D1, D2, 51.0, D3, D4, 55.0, 7.84)]   # same return as unsplit


def test_when_prices_cannot_be_fetched_the_list_is_still_recorded(market):
    market.evening(D1, ["AAA"])
    market.broken = True
    with pytest.raises(ConnectionError):
        market.evening(D2, ["AAA", "BBB"])
    assert [(s[0], s[1], s[2]) for s in market.signals()] == [("AAA", D1, None), ("BBB", D2, None)]

    market.broken = False
    market.evening(D3, ["AAA", "BBB"])       # the fills are picked up the next evening
    assert [(s[0], s[2], s[3]) for s in market.signals()] == [("AAA", D2, 102.0), ("BBB", D3, 10.0)]
