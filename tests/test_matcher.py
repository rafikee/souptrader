from datetime import date

import pytest

from src.pnl.matcher import match_equities, parse_time


def row(side, when, qty, amount, symbol="ABC", **extra):
    return {"id": f"{side}-{when}-{qty}", "side": side, "filled_time": when, "qty": qty,
            "amount": amount, "symbol": symbol, "platform": "alpaca", **extra}


def test_simple_round_trip():
    realized, trips, problems = match_equities([
        row("buy", "2025-03-03T15:00:00Z", 100, 1000.0),
        row("sell", "2025-03-10T15:00:00Z", 100, 1200.0),
    ])
    assert problems == []
    assert [e["profit"] for e in realized] == [200.0]
    (trip,) = trips
    assert trip["status"] == "closed"
    assert trip["opened"] == date(2025, 3, 3) and trip["closed"] == date(2025, 3, 10)
    assert trip["realized_pnl"] == 200.0
    assert trip["return_pct"] == pytest.approx(20.0)
    assert trip["days_held"] == 7
    assert (trip["buys"], trip["sells"]) == (1, 1)


def test_scaling_out_is_one_trade_and_profit_is_booked_per_sell():
    realized, trips, _ = match_equities([
        row("buy", "2025-03-03T15:00:00Z", 300, 3000.0),
        row("sell", "2025-03-10T15:00:00Z", 100, 1100.0),
        row("sell", "2025-04-10T15:00:00Z", 100, 1200.0),
        row("sell", "2025-05-10T15:00:00Z", 100, 900.0),
    ])
    # Three sells, three dated profits, so each month's total moves when it happens.
    assert [(e["date"].month, e["profit"]) for e in realized] == [(3, 100.0), (4, 200.0), (5, -100.0)]
    # But it was one trade.
    (trip,) = trips
    assert trip["status"] == "closed"
    assert trip["realized_pnl"] == pytest.approx(200.0)
    assert trip["sells"] == 3


def test_half_closed_position_is_an_open_trade_with_profit_so_far():
    realized, trips, _ = match_equities([
        row("buy", "2025-03-03T15:00:00Z", 300, 3000.0),
        row("sell", "2025-03-10T15:00:00Z", 150, 2700.0),
    ])
    assert realized[0]["profit"] == pytest.approx(1200.0)
    (trip,) = trips
    assert trip["status"] == "open" and trip["closed"] is None
    assert trip["realized_pnl"] == pytest.approx(1200.0)
    assert trip["shares_open"] == pytest.approx(150)
    assert trip["open_cost"] == pytest.approx(1500.0)
    assert trip["days_held"] is None


def test_first_in_first_out():
    realized, _, _ = match_equities([
        row("buy", "2025-03-03T15:00:00Z", 100, 1000.0),
        row("buy", "2025-03-04T15:00:00Z", 100, 2000.0),
        row("sell", "2025-03-05T15:00:00Z", 150, 3000.0),
    ])
    # 100 from the first lot at $10, then 50 from the second at $20.
    assert [(e["shares"], e["cost"]) for e in realized] == [(100, 1000.0), (50, 1000.0)]
    assert sum(e["profit"] for e in realized) == pytest.approx(1000.0)


def test_alab_day_partial_fill_and_two_round_trips():
    """2025-08-06, as Alpaca recorded it. The 154-share sell was a partial fill
    of a 170-share order that was then cancelled; the job used to drop it."""
    realized, trips, problems = match_equities([
        # Stored newest first, as the sync inserts them, to prove order comes from the times.
        row("sell", "2025-08-06T19:09:28.547Z", 170, 29741.296, "ALAB"),
        row("buy", "2025-08-06T18:48:38.179Z", 170, 29557.9, "ALAB"),
        row("sell", "2025-08-06T14:40:48.391Z", 16, 2830.9888, "ALAB"),
        row("sell", "2025-08-06T14:40:03.087Z", 154, 27285.72, "ALAB"),
        row("buy", "2025-08-06T14:37:17.905Z", 170, 29913.2, "ALAB"),
    ])
    assert problems == []
    assert sum(e["profit"] for e in realized) == pytest.approx(386.9048)
    assert [t["status"] for t in trips] == ["closed", "closed"]
    assert [round(t["realized_pnl"], 2) for t in trips] == [203.51, 183.40]
    assert [t["days_held"] for t in trips] == [0, 0]


def test_spin_off_moves_cost_without_changing_the_total():
    """MOD spun off THRM on 2026-10-02. $2,227.81 of MOD's cost moved to THRM."""
    realized, trips, problems = match_equities([
        row("buy", "2026-05-28T15:00:00Z", 75, 20437.5, "MOD"),
        row("buy", "2026-06-26T15:21:03Z", 37, 9882.1006, "MOD"),
        row("basis_adjustment", "2026-10-02", 0, -2227.81, "MOD"),
        row("buy", "2026-10-02", 49.97328, 2227.81, "THRM"),
        row("sell", "2026-12-10T15:00:00Z", 112, 30000.0, "MOD"),
        row("sell", "2026-12-10T15:05:00Z", 49.97328, 2500.0, "THRM"),
    ])
    assert problems == []
    mod, thrm = trips
    assert mod["cost"] == pytest.approx(30319.6006 - 2227.81)
    assert mod["realized_pnl"] == pytest.approx(30000.0 - (30319.6006 - 2227.81))
    assert thrm["status"] == "closed"            # a fractional position closes cleanly
    assert thrm["realized_pnl"] == pytest.approx(2500.0 - 2227.81)
    # Nothing was created or lost: total profit is total proceeds minus what was paid.
    assert sum(e["profit"] for e in realized) == pytest.approx(32500.0 - 30319.6006)


def test_fractional_shares_are_not_truncated():
    realized, trips, problems = match_equities([
        row("buy", "2023-03-31", 5, 982.6, "ADI"),
        row("buy", "2023-06-14", 0.02, 4.3, "ADI"),
        row("sell", "2023-07-28", 0.02, 4.37, "ADI"),
        row("sell", "2023-07-28", 5, 992.51, "ADI"),
    ])
    assert problems == []
    assert len(trips) == 1 and trips[0]["status"] == "closed"
    assert sum(e["profit"] for e in realized) == pytest.approx(992.51 + 4.37 - 982.6 - 4.3)


def test_going_flat_and_re_entering_the_same_day_is_two_trades():
    _, trips, _ = match_equities([
        row("buy", "2025-03-03T14:35:00Z", 100, 1000.0),
        row("sell", "2025-03-03T15:00:00Z", 100, 1010.0),
        row("buy", "2025-03-03T18:00:00Z", 100, 1020.0),
        row("sell", "2025-03-03T19:00:00Z", 100, 1000.0),
    ])
    assert [round(t["realized_pnl"], 2) for t in trips] == [10.0, -20.0]


def test_date_only_rows_keep_buys_before_sells():
    """Rows from older brokers have no time. A day's buys still come first."""
    _, trips, problems = match_equities([
        row("sell", "2016-06-01", 100, 1100.0),
        row("buy", "2016-06-01", 100, 1000.0),
    ])
    assert problems == []
    assert trips[0]["realized_pnl"] == pytest.approx(100.0)


def test_sell_of_shares_the_database_does_not_have_is_reported():
    realized, trips, problems = match_equities([
        row("buy", "2025-03-03T15:00:00Z", 100, 1000.0),
        row("sell", "2025-03-04T15:00:00Z", 150, 1800.0),
    ])
    assert realized == []
    assert len(problems) == 1 and "150" in problems[0] and "100" in problems[0]
    assert trips[0]["status"] == "open"


def test_evening_fill_stays_on_its_new_york_day():
    # 7:30pm Eastern on Jan 30 is 00:30 UTC on Jan 31.
    day, stamp = parse_time("2026-01-31T00:30:00Z")
    assert day == date(2026, 1, 30)
    assert stamp.hour == 0
    assert parse_time("2016-06-01") == (date(2016, 6, 1), None)
    # Alpaca sends anything from zero to six decimals on the seconds.
    assert parse_time("2024-06-04T16:24:19Z")[0] == date(2024, 6, 4)
    assert parse_time("2024-12-26T16:14:05.9Z")[0] == date(2024, 12, 26)
    assert parse_time("2025-08-06T14:40:45.64315Z")[0] == date(2025, 8, 6)


def test_a_strategy_is_matched_apart_from_the_owners_own_trades():
    # The swing bot and Rafik in the same stock, interleaved: each keeps its own lots and round trip.
    realized, trips, problems = match_equities([
        row("buy", "2025-03-03T15:00:00Z", 10, 1000.0, owner="Rafik"),
        row("buy", "2025-03-04T15:00:00Z", 5, 600.0, owner="Rafik", strategy="swing"),
        row("sell", "2025-03-05T15:00:00Z", 5, 700.0, owner="Rafik", strategy="swing"),
        row("sell", "2025-03-06T15:00:00Z", 10, 900.0, owner="Rafik"),
    ])
    assert problems == []
    by = {t["strategy"]: t for t in trips}
    assert by["swing"]["realized_pnl"] == 100.0 and by["swing"]["status"] == "closed"
    assert by[None]["realized_pnl"] == -100.0
