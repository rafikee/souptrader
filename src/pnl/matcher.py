"""Turns the stock rows of the `trades` table into profit and into trades.

Two things come out of one pass over the rows:

  * realized events: every time shares are sold, the profit on those shares,
    dated the day of the sell. The monthly, quarterly and yearly totals are
    sums of these, so selling half a position shows up the day it happens.
  * round trips: one per trade. A trade opens when a stock goes from zero
    shares to some and closes when it is back to zero. Every buy and sell in
    between belongs to it, whether that was adding, scaling out or a partial
    fill. A trade that is still open is listed too, with what it has realized
    so far.

Each person's shares are their own: rows carry an `owner`, and a sell only
ever closes buys of the same owner in the same stock. Within one owner the
broker does not matter, because shares have moved between brokers over the years.
An automated strategy's orders (`strategy`, e.g. 'swing') are matched apart from
the owner's own trades in the same stock, so the bot's round trips are its own.

Shares are matched first-in-first-out. Alpaca's app shows average cost instead,
so a partial sell can show a different profit there until the position is fully
closed, at which point the two agree.

No pandas and no database in here, so it can be tested with plain rows.
"""

from collections import defaultdict, deque
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

EASTERN = ZoneInfo("America/New_York")

# Share counts are floats (spin-offs hand out fractions). Anything smaller than
# this is rounding dust and counts as zero.
EPS = 1e-6

BASIS_ADJUSTMENT = "basis_adjustment"


def parse_time(filled_time):
    """Return (trading date, UTC datetime or None) for a `filled_time` value.

    Alpaca rows carry a UTC timestamp. The trading date is the date in New York,
    so a fill at 7:30pm Eastern in winter stays on the day it happened instead
    of landing on the next UTC day. Rows loaded by hand from older brokers only
    have a date, and get no time.
    """
    text = str(filled_time).strip()
    if len(text) <= 10:
        return date.fromisoformat(text), None
    stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(EASTERN).date(), stamp.astimezone(timezone.utc)


def _sort_key(item):
    """Order within a day: real fill times where they exist.

    Rows with only a date cannot be ordered against each other, so on those
    days buys (and cost adjustments) go first and sells last, which is what the
    job has always done for them.
    """
    index, row, day, stamp = item
    if stamp is not None:
        return (day, 1, stamp.timestamp(), index)
    return (day, 2 if row["side"] == "sell" else 0, 0.0, index)


def _new_trip(symbol, day, row):
    return {
        "symbol": symbol,
        "status": "open",
        "opened": day,
        "closed": None,
        "shares": 0.0,        # every share bought during the trade
        "cost": 0.0,          # what all of those shares cost
        "proceeds": 0.0,      # what the sold shares brought in
        "cost_sold": 0.0,     # what the sold shares had cost
        "realized_pnl": 0.0,
        "buys": 0,
        "sells": 0,
        "platform": row.get("platform"),
        "owner": row.get("owner"),
        "strategy": row.get("strategy"),
    }


def _finish(trip, lots):
    trip["shares_open"] = sum(lot["qty"] for lot in lots)
    trip["open_cost"] = sum(lot["cost"] for lot in lots)
    sold = trip["cost_sold"]
    trip["return_pct"] = trip["realized_pnl"] / sold * 100 if sold > EPS else None
    trip["days_held"] = (trip["closed"] - trip["opened"]).days if trip["closed"] else None
    return trip


def match_equities(rows):
    """Match stock buys and sells.

    `rows` are dicts with at least: side, filled_time, qty, amount, symbol.
    `side` is 'buy', 'sell' or 'basis_adjustment'. A basis adjustment moves
    cost onto or off the shares currently held (its `amount` is signed) without
    changing how many there are, which is how a spin-off is recorded.

    Returns (realized, round_trips, problems):
      realized     one dict per sell, per lot it sold from
      round_trips  closed and open trades, oldest first
      problems     sentences describing rows that could not be matched
    """
    items = []
    for index, row in enumerate(rows):
        day, stamp = parse_time(row["filled_time"])
        items.append((index, row, day, stamp))
    items.sort(key=_sort_key)

    lots = defaultdict(deque)   # (owner, strategy, symbol) -> open lots, oldest first
    current = {}                # (owner, strategy, symbol) -> the trade that is open in it
    realized, trips, problems = [], [], []

    for _, row, day, _ in items:
        symbol = row["symbol"]
        key = (row.get("owner"), row.get("strategy"), symbol)
        side = row["side"]
        qty = float(row["qty"] or 0)
        amount = float(row["amount"] or 0)

        if side == "buy":
            if qty <= EPS:
                problems.append(f"{day} {symbol}: a buy with no shares (id {row.get('id')}), ignored")
                continue
            trip = current.get(key)
            if trip is None:
                trip = current[key] = _new_trip(symbol, day, row)
                trips.append(trip)
            lots[key].append({"qty": qty, "cost": amount, "date": day})
            trip["shares"] += qty
            trip["cost"] += amount
            trip["buys"] += 1

        elif side == BASIS_ADJUSTMENT:
            held = sum(lot["qty"] for lot in lots[key])
            trip = current.get(key)
            if trip is None or held <= EPS:
                problems.append(
                    f"{day} {symbol}: a cost adjustment of {amount:,.2f} but no shares are held, ignored")
                continue
            for lot in lots[key]:
                lot["cost"] += amount * lot["qty"] / held
            trip["cost"] += amount

        elif side == "sell":
            held = sum(lot["qty"] for lot in lots[key])
            if qty <= EPS or qty > held + EPS:
                problems.append(
                    f"{day} {symbol}: a sell of {qty:g} shares but the database only has "
                    f"{held:g}, so its profit is not counted (id {row.get('id')})")
                continue
            trip = current[key]
            left = qty
            while left > EPS and lots[key]:
                lot = lots[key][0]
                take = min(left, lot["qty"])
                cost = lot["cost"] * take / lot["qty"]
                proceeds = amount * take / qty
                realized.append({
                    "date": day,
                    "symbol": symbol,
                    "shares": take,
                    "cost": cost,
                    "proceeds": proceeds,
                    "profit": proceeds - cost,
                    "buy_date": lot["date"],
                })
                trip["cost_sold"] += cost
                trip["realized_pnl"] += proceeds - cost
                lot["qty"] -= take
                lot["cost"] -= cost
                left -= take
                if lot["qty"] <= EPS:
                    lots[key].popleft()
            trip["proceeds"] += amount
            trip["sells"] += 1
            if not lots[key]:
                trip["status"] = "closed"
                trip["closed"] = day
                del current[key]

        else:
            problems.append(f"{day} {symbol}: unknown side {side!r} (id {row.get('id')}), ignored")

    for trip in trips:
        _finish(trip, lots[(trip["owner"], trip["strategy"], trip["symbol"])] if trip["status"] == "open" else ())
    return realized, trips, problems
