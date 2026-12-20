"""Copies new activity in a Schwab account into the database.

  buys, sells   -> trades
  dividends     -> trades   (asset_class 'dividend')
  transfers     -> funds    (CSD in, CSW out)

There is one `Account` per Schwab account, and every row is written with that
account's owner. An account says which of its stocks are long-term investing.
Those rows are marked long_term, which summary.py leaves out of everything it
builds, so they never reach the website. Everything else in the account is
trading: it is marked short_term and counts toward realized profit like an
Alpaca trade, matched against that owner's shares only (see matcher.py).

Deposits go to `funds` and not to `swings_funding`. Bank interest is skipped.

An account can have an `after` day: rows up to it were entered by hand and are
left exactly as they are. Later ones are added when the database does not have
them yet. "Has it" is decided by what the row says (day, kind, symbol, amount),
not by its id alone, so if SnapTrade ever hands the same transaction back under
a new id it is still not added twice.
"""

from collections import Counter
from dataclasses import dataclass

PLATFORM = "schwab"
EVERYTHING = "*"


@dataclass(frozen=True)
class Account:
    owner: str
    account_id: str
    long_term: frozenset        # symbols, or {EVERYTHING}
    after: str = ""             # only days later than this are copied

    def category(self, symbol):
        if EVERYTHING in self.long_term or symbol in self.long_term:
            return "long_term"
        return "short_term"


def parse_accounts(text):
    """Read the SNAPTRADE_ACCOUNTS setting: accounts separated by ';', each
    `owner|account id|long-term symbols|after`. The symbols are separated by
    '+', or are '*' for an account that is all long-term. `after` is optional.

        Rafik|65e9...|*|2025-05-29;Sam|119f...|VTI+VXUS
    """
    accounts = []
    for part in filter(None, (p.strip() for p in (text or "").split(";"))):
        fields = [f.strip() for f in part.split("|")]
        if len(fields) not in (3, 4) or not all(fields[:3]):
            raise ValueError("SNAPTRADE_ACCOUNTS: each account is 'owner|account id|"
                             "long-term symbols|after', and this one is not")
        accounts.append(Account(fields[0], fields[1], frozenset(fields[2].split("+")),
                                fields[3] if len(fields) == 4 else ""))
    return accounts

SKIPPED_TYPES = {"INTEREST"}

REINVESTED_BUY = "More shares bought with dividend"
REINVESTED_DIVIDEND = "Dividend that got reinvested"


def _day(transaction):
    return str(transaction["date"])[:10]


def _symbol(transaction):
    return (transaction.get("instrument") or {}).get("symbol")


def _amount(transaction):
    return round(abs(float(transaction["amount"])), 2)


def to_rows(transactions, account):
    """Turn SnapTrade transactions into (trades rows, funds rows, problems).

    Only transactions after `account.after` are looked at. A kind this does not
    know (a split, a fee, a sale of something odd) is not guessed at: it is
    reported in `problems` so someone decides how to record it.
    """
    recent = [t for t in transactions if _day(t) > account.after]
    owner = account.owner
    # A dividend that is reinvested shows up as a dividend and a buy of the
    # same stock for the same money on the same day.
    reinvested = Counter((_day(t), _symbol(t), _amount(t))
                         for t in recent if t["type"] == "DIVIDEND")
    bought = {(_day(t), _symbol(t), _amount(t)) for t in recent if t["type"] == "BUY"}
    buys_seen = Counter()

    trades, funds, problems = [], [], []
    for t in sorted(recent, key=lambda t: (_day(t), t["transaction_id"])):
        kind, day, amount = t["type"], _day(t), _amount(t)
        # The account is part of the id: two accounts making the same purchase
        # on the same day must not collide.
        row_id = f"snaptrade-{account.account_id[:8]}-{t['transaction_id']}"
        category = account.category(_symbol(t))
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
                "platform": PLATFORM, "status": "filled", "category": category,
                "symbol": _symbol(t), "asset_class": "us_equity", "description": description,
                "owner": owner,
            })
        elif kind == "DIVIDEND":
            trades.append({
                "id": row_id, "side": None, "filled_time": day, "amount": amount,
                "qty": None, "price": None, "platform": PLATFORM, "status": None,
                "category": category, "symbol": _symbol(t), "asset_class": "dividend",
                "description": REINVESTED_DIVIDEND if (day, _symbol(t), amount) in bought else None,
                "owner": owner,
            })
        elif kind == "TRANSFER":
            flow = "CSD" if float(t["amount"]) > 0 else "CSW"
            funds.append((row_id, flow, day, amount, PLATFORM, owner))
        else:
            problems.append(f"{owner}'s Schwab {day}: a '{kind}' of {t['amount']} "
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


def sync(conn, account, transactions):
    """Add what the database lacks of one account. All of it commits, or none.

    Returns the list of things someone has to look at.
    """
    from .sync import TRADE_COLUMNS

    trades, funds, problems = to_rows(transactions, account)

    names = ["id", "side", "filled_time", "amount", "symbol", "asset_class"]
    stored = [dict(zip(names, row)) for row in conn.execute(
        f"SELECT {', '.join(names)} FROM trades "
        "WHERE platform = ? AND owner = ? AND filled_time > ?",
        (PLATFORM, account.owner, account.after))]
    new_trades = _missing(trades, _trade_key, {row["id"] for row in stored},
                          Counter(_trade_key(row) for row in stored))

    stored_funds = conn.execute(
        "SELECT id, type, date, amount FROM funds WHERE platform = ? AND owner = ? AND date > ?",
        (PLATFORM, account.owner, account.after)).fetchall()
    new_funds = _missing(
        funds, lambda f: (f[2], f[1], round(float(f[3]), 2)),
        {row[0] for row in stored_funds},
        Counter((row[2], row[1], round(float(row[3]), 2)) for row in stored_funds))

    with conn:
        conn.executemany(
            f"INSERT INTO trades ({', '.join(TRADE_COLUMNS)}) "
            f"VALUES ({', '.join('?' * len(TRADE_COLUMNS))})",
            [[row.get(c) for c in TRADE_COLUMNS] for row in new_trades])
        conn.executemany(
            "INSERT INTO funds (id, type, date, amount, platform, owner) "
            "VALUES (?, ?, ?, ?, ?, ?)", new_funds)

    fills = sum(1 for row in new_trades if row["side"])
    print(f"Schwab ({account.owner}): added {fills} buys or sells, "
          f"{len(new_trades) - fills} dividends, {len(new_funds)} transfers.")
    return problems


def sync_all(conn, accounts, snaptrade):
    """Copy every account, then report connections that have stopped working."""
    problems = []
    for account in accounts:
        problems += sync(conn, account, snaptrade.transactions(account.account_id))
    for name in snaptrade.disabled_connections():
        problems.append(f"SnapTrade's connection to {name} has stopped working. Sign in again "
                        "at dashboard.snaptrade.com to reconnect it; until then nothing new "
                        "is copied.")
    return problems


def add_strategy_columns(conn):
    """Give `trades` and `round_trips` a strategy column if they lack it. Empty for
    Rafik's own trades; 'swing' for the swing bot's (see sync.strategy_of)."""
    with conn:
        for table in ("trades", "round_trips"):
            columns = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
            if columns and "strategy" not in columns:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN strategy TEXT")


def add_owner_columns(conn, default_owner):
    """Give `trades`, `funds` and `round_trips` their owner column if they lack
    it, and mark every row that has no owner as `default_owner`'s. Everything in
    the database before the second person's account was added was one person's.
    Safe to run every night: once done it changes nothing."""
    with conn:
        for table in ("trades", "funds", "round_trips"):
            columns = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
            if columns and "owner" not in columns:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN owner TEXT")
        for table in ("trades", "funds"):
            conn.execute(f"UPDATE {table} SET owner = ? WHERE owner IS NULL", (default_owner,))
