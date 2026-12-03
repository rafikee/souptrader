import sqlite3

import pytest

import screener_list


def stock(ticker, score, sharia="COMPLIANT"):
    return {"Ticker": ticker, "Company": f"{ticker} Inc", "Sector": "Technology",
            "Industry": "Software", "Country": "USA", "Market Cap": 5_000_000_000,
            "Price": 100.5, "Change": 0.0123, "Volume": 2_500_000, "Score": score, "RS": 40.2,
            "Vol Ratio": 1.1, "Base Depth %": 22.5, "Tightness": 3.4, "Vol Dry-Up": 0,
            "Vol Surge": 1, "Near Pivot": 1, "Conds Met": 6, "Sharia": sharia}


@pytest.fixture
def conn():
    conn = sqlite3.connect(":memory:")
    yield conn
    conn.close()


def test_nothing_stored_yet(conn):
    assert screener_list.load_latest(conn, "v2") == (None, [])


def test_list_round_trip_best_score_first(conn):
    screener_list.save_list(conn, [stock("AAA", 60), stock("BBB", 90, "FAILED")], "v2",
                            "2026-12-02", "CONFIRMED UPTREND")
    run, rows = screener_list.load_latest(conn, "v2")
    assert run == {"run_date": "2026-12-02", "market_status": "CONFIRMED UPTREND", "note": None}
    assert [(r["ticker"], r["score"], r["sharia"]) for r in rows] == [
        ("BBB", 90, "FAILED"), ("AAA", 60, "COMPLIANT")]
    assert rows[0]["market_cap"] == 5_000_000_000 and rows[0]["change"] == 0.0123
    assert rows[0]["base_depth"] == 22.5 and rows[0]["near_pivot"] == 1


def test_first_run_has_nothing_to_call_new(conn):
    screener_list.save_list(conn, [stock("AAA", 60)], "v2", "2026-12-02", "DOWNTREND")
    _, rows = screener_list.load_latest(conn, "v2")
    assert (rows[0]["days_on_list"], rows[0]["is_new"]) == (1, None)


def test_new_and_days_on_list(conn):
    screener_list.save_list(conn, [stock("AAA", 60), stock("CCC", 50)], "v2", "2026-12-01", "X")
    screener_list.save_list(conn, [stock("AAA", 60)], "v2", "2026-12-02", "X")
    screener_list.save_list(conn, [stock("AAA", 60), stock("BBB", 70), stock("CCC", 50)], "v2",
                            "2026-12-03", "X")
    _, rows = screener_list.load_latest(conn, "v2")
    assert {r["ticker"]: (r["days_on_list"], r["is_new"]) for r in rows} == {
        "AAA": (3, False),
        "BBB": (1, True),
        "CCC": (1, True),     # it was off the list yesterday, so its count starts again
    }


def test_rerun_replaces_the_day(conn):
    screener_list.save_list(conn, [stock("AAA", 60), stock("BBB", 70)], "v2", "2026-12-02", "X",
                            note="BBB: sharia check failed")
    screener_list.save_list(conn, [stock("AAA", 61)], "v2", "2026-12-02", "X")
    run, rows = screener_list.load_latest(conn, "v2")
    assert run["note"] is None
    assert [(r["ticker"], r["score"]) for r in rows] == [("AAA", 61)]


def test_empty_list_is_a_real_result(conn):
    screener_list.save_list(conn, [stock("AAA", 60)], "v2", "2026-12-01", "X")
    screener_list.save_list(conn, [], "v2", "2026-12-02", "DOWNTREND")
    run, rows = screener_list.load_latest(conn, "v2")
    assert run["run_date"] == "2026-12-02" and rows == []
