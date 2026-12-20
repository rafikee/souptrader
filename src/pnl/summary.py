"""Rebuilds the summary tables and the trade table from the `trades` table.

Everything here is derived, so every run throws the old tables away and writes
them again in one transaction. A corrected or removed row can therefore never
leave an old number behind.

What goes into realized profit:

  stocks      profit on the shares sold, on the day of the sell (see matcher.py)
  options     cash in or out on the day of each fill. A contract is not tracked
              as a trade: selling a call books the premium that day, buying one
              books the cost that day.
  fees        subtracted on their date
  dividends   added on their date
  interest    added on their date

Rows marked long_term or rsu are investing, not trading, and are left out of
all of it.
"""

from collections import defaultdict

from .matcher import match_equities, parse_time

EXCLUDED_CATEGORIES = ("long_term", "rsu")

ROUND_TRIPS_SCHEMA = """
CREATE TABLE IF NOT EXISTS round_trips (
    id INTEGER PRIMARY KEY,
    symbol TEXT NOT NULL,
    status TEXT NOT NULL,       -- 'open' or 'closed'
    opened TEXT NOT NULL,       -- day of the first buy
    closed TEXT,                -- day the last share was sold
    shares REAL,                -- every share bought during the trade
    shares_open REAL,           -- shares still held (0 once closed)
    cost REAL,                  -- what all the shares bought cost
    open_cost REAL,             -- what the shares still held cost
    proceeds REAL,              -- what the shares sold brought in
    realized_pnl REAL,          -- profit on the shares sold so far
    return_pct REAL,            -- realized_pnl as a percent of what those shares cost
    days_held INTEGER,          -- opened to closed
    buys INTEGER,
    sells INTEGER,
    platform TEXT,
    owner TEXT,                 -- whose trade it is
    strategy TEXT               -- 'swing' for the swing bot's trades, empty for Rafik's own
)
"""


def _is_excluded(row):
    category = row.get("category") or ""
    return any(word in category for word in EXCLUDED_CATEGORIES)


def _quarter(day):
    return f"{day.year}-Q{(day.month - 1) // 3 + 1}"


def _mean(values):
    return sum(values) / len(values) if values else 0


def build(rows):
    """Compute every derived table from the raw `trades` rows.

    Returns a dict with: monthly, quarterly, yearly, stock_pnl, round_trips,
    problems.
    """
    rows = [row for row in rows if not _is_excluded(row)]

    monthly = defaultdict(float)
    quarterly = defaultdict(float)
    yearly = defaultdict(float)
    fees = defaultdict(float)
    dividends = defaultdict(float)
    options = defaultdict(float)

    def book(day, amount):
        monthly[day.strftime("%Y-%m")] += amount
        quarterly[_quarter(day)] += amount
        yearly[day.year] += amount

    equities = [row for row in rows if row["asset_class"] == "us_equity"]
    realized, trips, problems = match_equities(equities)
    for event in realized:
        book(event["date"], event["profit"])

    for row in rows:
        asset_class = row["asset_class"]
        if asset_class == "us_equity":
            continue
        amount = float(row["amount"] or 0)
        if amount == 0:
            continue
        day, _ = parse_time(row["filled_time"])
        if asset_class == "us_option":
            signed = -amount if row["side"] == "buy" else amount
            options[day.year] += signed
            book(day, signed)
        elif asset_class == "fee":
            fees[day.year] -= amount
            book(day, -amount)
        elif asset_class == "dividend":
            dividends[day.year] += amount
            book(day, amount)
        elif asset_class == "interest":
            book(day, amount)

    closed_by_year = defaultdict(list)
    stock_pnl = defaultdict(float)
    for trip in trips:
        if trip["status"] == "closed":
            year = trip["closed"].year
            closed_by_year[year].append(trip)
            stock_pnl[(trip["symbol"], year)] += trip["realized_pnl"]

    yearly_rows = []
    for year in sorted(yearly):
        closed = closed_by_year.get(year, [])
        winners = [t for t in closed if t["realized_pnl"] > 0]
        losers = [t for t in closed if t["realized_pnl"] <= 0]
        total_cost = sum(t["cost"] for t in closed)
        yearly_rows.append({
            "year": year,
            "realized_profit": round(yearly[year], 2),
            "options_profit": round(options[year], 2),
            "total_fees": round(fees[year], 2),
            "total_dividends": round(dividends[year], 2),
            "total_trades_closed": len(closed),
            "win_rate": round(len(winners) / len(closed) * 100, 2) if closed else 0,
            "avg_trade_duration": round(_mean([t["days_held"] for t in closed]), 2),
            "avg_profit_per_trade": round(_mean([t["realized_pnl"] for t in closed]), 2),
            "avg_position_size": round(_mean([t["cost"] for t in closed]), 2),
            "simple_avg_return": round(_mean([t["return_pct"] for t in closed]), 2),
            "position_weighted_return": round(
                sum(t["realized_pnl"] for t in closed) / total_cost * 100, 2) if total_cost else 0,
            "avg_winning_position_size": round(_mean([t["cost"] for t in winners]), 2),
            "avg_winning_return_pct": round(_mean([t["return_pct"] for t in winners]), 2),
            "avg_losing_position_size": round(_mean([t["cost"] for t in losers]), 2),
            "avg_losing_return_pct": round(_mean([t["return_pct"] for t in losers]), 2),
        })

    return {
        "monthly": {month: round(value, 2) for month, value in sorted(monthly.items())},
        "quarterly": {quarter: round(value, 2) for quarter, value in sorted(quarterly.items())},
        "yearly": yearly_rows,
        "stock_pnl": {key: round(value, 2) for key, value in sorted(stock_pnl.items())},
        "round_trips": trips,
        "problems": problems,
    }


def write(conn, result):
    """Replace the derived tables with `result`, all or nothing."""
    conn.execute(ROUND_TRIPS_SCHEMA)
    with conn:
        for table in ("monthly_summary", "quarterly_summary", "yearly_summary",
                      "yearly_stock_pnl", "round_trips"):
            conn.execute(f"DELETE FROM {table}")

        conn.executemany(
            "INSERT INTO monthly_summary (month, realized_profit) VALUES (?, ?)",
            result["monthly"].items())
        conn.executemany(
            "INSERT INTO quarterly_summary (quarter, realized_profit) VALUES (?, ?)",
            result["quarterly"].items())

        columns = ["year", "realized_profit", "options_profit", "total_fees", "total_dividends",
                   "total_trades_closed", "win_rate", "avg_trade_duration", "avg_profit_per_trade",
                   "avg_position_size", "simple_avg_return", "position_weighted_return",
                   "avg_winning_position_size", "avg_winning_return_pct",
                   "avg_losing_position_size", "avg_losing_return_pct"]
        conn.executemany(
            f"INSERT INTO yearly_summary ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' * len(columns))})",
            [[row[c] for c in columns] for row in result["yearly"]])

        conn.executemany(
            "INSERT INTO yearly_stock_pnl (ticker, year, profit) VALUES (?, ?, ?)",
            [(ticker, year, profit) for (ticker, year), profit in result["stock_pnl"].items()])

        conn.executemany(
            "INSERT INTO round_trips (id, symbol, status, opened, closed, shares, shares_open, "
            "cost, open_cost, proceeds, realized_pnl, return_pct, days_held, buys, sells, platform, "
            "owner, strategy) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(
                number,
                t["symbol"],
                t["status"],
                t["opened"].isoformat(),
                t["closed"].isoformat() if t["closed"] else None,
                round(t["shares"], 6),
                round(t["shares_open"], 6),
                round(t["cost"], 2),
                round(t["open_cost"], 2),
                round(t["proceeds"], 2),
                round(t["realized_pnl"], 2),
                round(t["return_pct"], 2) if t["return_pct"] is not None else None,
                t["days_held"],
                t["buys"],
                t["sells"],
                t["platform"],
                t["owner"],
                t.get("strategy"),
            ) for number, t in enumerate(result["round_trips"], start=1)])


def rebuild(conn):
    """Read `trades`, rebuild every derived table, return the list of problems."""
    cursor = conn.execute(
        "SELECT id, side, filled_time, amount, qty, platform, category, symbol, asset_class, owner, strategy "
        "FROM trades ORDER BY rowid")
    names = [column[0] for column in cursor.description]
    rows = [dict(zip(names, values)) for values in cursor]
    result = build(rows)
    write(conn, result)
    closed = sum(1 for t in result["round_trips"] if t["status"] == "closed")
    print(f"Summaries rebuilt from {len(rows)} rows: {len(result['monthly'])} months, "
          f"{closed} closed trades, {len(result['round_trips']) - closed} open.")
    return result["problems"]
