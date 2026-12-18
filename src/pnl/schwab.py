"""Copies new activity in the Schwab account into the database.

  buys, sells   -> trades   (category 'long_term')
  dividends     -> trades   (asset_class 'dividend', category 'long_term')
  transfers     -> funds    (CSD in, CSW out)

The Schwab account is long-term investing, not trading. Every row written here
is marked long_term, which summary.py leaves out of everything it builds, so
none of this reaches the website. It is in the database for analysis only.
Deposits go to `funds` and not to `swings_funding`, which is the trading
accounts' money only.

Bank interest (a cent most months) is skipped, as it always was when these rows
were typed in by hand.

Rows up to LAST_MANUAL_DAY were entered by hand and are left exactly as they
are. Later ones are added when the database does not have them yet. "Has it"
is decided by what the row says (day, kind, symbol, amount), not by its id
alone, so if SnapTrade ever hands the same transaction back under a new id it
is still not added twice.
"""

from collections import Counter

PLATFORM = "schwab"
LAST_MANUAL_DAY = "2025-05-29"

SKIPPED_TYPES = {"INTEREST"}

REINVESTED_BUY = "More shares bought with dividend"
REINVESTED_DIVIDEND = "Dividend that got reinvested"


def _day(transaction):
    return str(transaction["date"])[:10]


def _symbol(transaction):
    return (transaction.get("instrument") or {}).get("symbol")


def _amount(transaction):
    return round(abs(float(transaction["amount"])), 2)


def to_rows(transactions):
    """Turn SnapTrade transactions into (trades rows, funds rows, problems).

    Only transactions after LAST_MANUAL_DAY are looked at. A kind this does not
    know (a split, a fee, a sale of something odd) is not guessed at: it is
    reported in `problems` so someone decides how to record it.
    """
    recent = [t for t in transactions if _day(t) > LAST_MANUAL_DAY]
    # A dividend that is reinvested shows up as a dividend and a buy of the
    # same stock for the same money on the same day.
    reinvested = Counter((_day(t), _symbol(t), _amount(t))
                         for t in recent if t["type"] == "DIVIDEND")
    buys_seen = Counter()

    trades, funds, problems = [], [], []
    for t in sorted(recent, key=lambda t: (_day(t), t["transaction_id"])):
        kind, day, amount = t["type"], _day(t), _amount(t)
        row_id = f"snaptrade-{t['transaction_id']}"
        if kind in SKIPPED_TYPES:
            continue
        if kind in ("BUY", "SELL"):
            description = None
            pair = (day, _symbol(t), amount)
            if kind == "BUY" and buys_seen[pair] < reinvested[pair]:
                buys_seen[pair] += 1
                description = REINVESTED_BUY
            trades.append({
                "id": row_id, "side": kind.lower(), "filled_time": day, "amount": amount,
                "qty": round(abs(float(t["units"])), 4), "price": round(float(t["price"]), 4),
                "platform": PLATFORM, "status": "filled", "category": "long_term",
                "symbol": _symbol(t), "asset_class": "us_equity", "description": description,
            })
        elif kind == "DIVIDEND":
            trades.append({
                "id": row_id, "side": None, "filled_time": day, "amount": amount,
                "qty": None, "price": None, "platform": PLATFORM, "status": None,
                "category": "long_term", "symbol": _symbol(t), "asset_class": "dividend",
                "description": REINVESTED_DIVIDEND,
            })
        elif kind == "TRANSFER":
            flow = "CSD" if float(t["amount"]) > 0 else "CSW"
            funds.append((row_id, flow, day, amount, PLATFORM))
        else:
            problems.append(f"Schwab {day}: a '{kind}' of {t['amount']} "
                            f"({t.get('description') or 'no description'}) was not recorded, "
                            "because this job does not know that kind")
    return trades, funds, problems


def _trade_key(row):
    return (row["filled_time"], row["side"] or row["asset_class"], row["symbol"],
            round(float(row["amount"]), 2))


def _missing(candidates, key, known_ids, have):
    """The candidates the database lacks. `have` counts what it holds per key,
    so two real buys of the same amount on one day are both kept."""
    new = []
    for candidate in candidates:
        row_id = candidate["id"] if isinstance(candidate, dict) else candidate[0]
        if row_id in known_ids:
            have[key(candidate)] -= 1
            continue
    for candidate in candidates:
        row_id = candidate["id"] if isinstance(candidate, dict) else candidate[0]
        if row_id in known_ids:
            continue
        if have[key(candidate)] > 0:
            have[key(candidate)] -= 1
            continue
        new.append(candidate)
    return new


def sync(conn, account):
    """Add what the database lacks. All of it commits, or none.

    Returns the list of things someone has to look at.
    """
    from .sync import TRADE_COLUMNS

    trades, funds, problems = to_rows(account.transactions())

    names = ["id", "side", "filled_time", "amount", "symbol", "asset_class"]
    stored = [dict(zip(names, row)) for row in conn.execute(
        f"SELECT {', '.join(names)} FROM trades WHERE platform = ? AND filled_time > ?",
        (PLATFORM, LAST_MANUAL_DAY))]
    new_trades = _missing(trades, _trade_key, {row["id"] for row in stored},
                          Counter(_trade_key(row) for row in stored))

    stored_funds = conn.execute(
        "SELECT id, type, date, amount FROM funds WHERE platform = ? AND date > ?",
        (PLATFORM, LAST_MANUAL_DAY)).fetchall()
    new_funds = _missing(
        funds, lambda f: (f[2], f[1], round(float(f[3]), 2)),
        {row[0] for row in stored_funds},
        Counter((row[2], row[1], round(float(row[3]), 2)) for row in stored_funds))

    with conn:
        conn.executemany(
            f"INSERT INTO trades ({', '.join(TRADE_COLUMNS)}) "
            f"VALUES ({', '.join('?' * len(TRADE_COLUMNS))})",
            [[row[c] for c in TRADE_COLUMNS] for row in new_trades])
        conn.executemany(
            "INSERT INTO funds (id, type, date, amount, platform) VALUES (?, ?, ?, ?, ?)",
            new_funds)

    fills = sum(1 for row in new_trades if row["side"])
    print(f"Schwab: added {fills} buys or sells, {len(new_trades) - fills} dividends, "
          f"{len(new_funds)} transfers.")

    for name in account.disabled_connections():
        problems.append(f"SnapTrade's connection to {name} has stopped working. Sign in again "
                        "at dashboard.snaptrade.com to reconnect it; until then nothing new "
                        "is copied.")
    return problems
