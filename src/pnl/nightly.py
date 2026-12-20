"""The nightly profit-and-loss job. Run from the project root:

    python -m src.pnl.nightly

Four steps, in order:
  1. sync       copy new fills, fees, dividends and transfers from Alpaca,
                then the long-term Schwab account's activity (schwab.py)
  2. summaries  rebuild the summary tables and the trade table
  3. positions  compare the database's positions with Alpaca's
  4. cash       compare the cash the database adds up to with Alpaca's

Exit codes, which pi/run-job.sh turns into alerts:
  0  everything is up to date and the positions match
  1  a step failed (Alpaca unreachable, bad key, database error). The traceback
     is in the log and nothing after the failing step ran.
  3  the job finished and the data is saved, but it does not add up: a sell
     that could not be matched to shares, or positions or cash that differ
     from Alpaca's. Someone has to look, usually to enter a corporate action by hand
     (see CLAUDE.md). Also used when the Schwab copy could not be made or found
     something it does not know how to record; the Alpaca side is unaffected.
"""

import os
import sqlite3
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NEEDS_A_LOOK = 3


def sync_schwab(conn):
    """Copy the Schwab account's new activity. Returns what needs a look.

    Schwab rows are long-term investing and feed nothing the website shows, so
    a failure here must not stop the Alpaca steps. It is reported at the end
    instead, and the job exits 3 so the alert still goes out.
    """
    from . import schwab
    from .snaptrade import SnapTradeReader

    names = ("SNAPTRADE_CLIENT_ID", "SNAPTRADE_CONSUMER_KEY", "SNAPTRADE_ACCOUNTS")
    if not any(os.getenv(name) for name in names):
        print("Schwab: no SnapTrade settings in .env, skipped.")
        return []
    try:
        accounts = schwab.parse_accounts(os.getenv("SNAPTRADE_ACCOUNTS"))
        reader = SnapTradeReader(os.getenv("SNAPTRADE_CLIENT_ID"),
                                 os.getenv("SNAPTRADE_CONSUMER_KEY"))
        return schwab.sync_all(conn, accounts, reader)
    except Exception as error:
        return [f"The copy from Schwab failed, nothing was added: "
                f"{type(error).__name__}: {str(error)[:300]}"]


def main():
    from dotenv import load_dotenv

    from . import reconcile, runlog, schwab, summary, sync
    from .alpaca import Alpaca

    load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
    alpaca = Alpaca(os.getenv("APCA_API_KEY_ID"), os.getenv("APCA_API_SECRET_KEY"))

    db_path = os.getenv("SOUPTRADER_DB") or os.path.join(PROJECT_ROOT, "data", "souptrader.db")
    conn = sqlite3.connect(db_path, timeout=30)
    try:
        schwab.add_owner_columns(conn, sync.OWNER)
        schwab.add_strategy_columns(conn)
        sync.sync(conn, alpaca)
        schwab_problems = sync_schwab(conn)
        unmatched = summary.rebuild(conn)
        mismatched = reconcile.check(conn, alpaca)
        cash = reconcile.check_cash(conn, alpaca)
        # Only reached when every step ran, so the website's "updated" time
        # is the last time the data was fully brought up to date.
        runlog.record(conn, mismatched, cash, unmatched)
    finally:
        conn.close()

    if not unmatched and not mismatched and not cash and not schwab_problems:
        return 0

    # Printed last on purpose: the alert quotes the end of the output.
    print()
    if mismatched:
        print("The database and Alpaca hold different positions:")
        for line in mismatched:
            print(f"  {line}")
    if cash:
        print("The cash does not match:")
        for line in cash:
            print(f"  {line}")
    if unmatched:
        print("Rows the profit calculation could not use:")
        for line in unmatched[:10]:
            print(f"  {line}")
        if len(unmatched) > 10:
            print(f"  ... and {len(unmatched) - 10} more")
    if unmatched or mismatched or cash:
        print("The new data is saved and the summaries are rebuilt. See CLAUDE.md, "
              "'When the nightly job says the data needs a look'.")
    if schwab_problems:
        print("The Schwab account:")
        for line in schwab_problems:
            print(f"  {line}")
    return NEEDS_A_LOOK


if __name__ == "__main__":
    sys.exit(main())
