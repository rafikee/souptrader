"""The nightly profit-and-loss job. Run from the project root:

    python -m src.pnl.nightly

Four steps, in order:
  1. sync       copy new fills, fees, dividends and transfers from Alpaca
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
     (see CLAUDE.md).
"""

import os
import sqlite3
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NEEDS_A_LOOK = 3


def main():
    from dotenv import load_dotenv

    from . import reconcile, runlog, summary, sync
    from .alpaca import Alpaca

    load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
    alpaca = Alpaca(os.getenv("APCA_API_KEY_ID"), os.getenv("APCA_API_SECRET_KEY"))

    db_path = os.getenv("SOUPTRADER_DB") or os.path.join(PROJECT_ROOT, "data", "souptrader.db")
    conn = sqlite3.connect(db_path, timeout=30)
    try:
        sync.sync(conn, alpaca)
        unmatched = summary.rebuild(conn)
        mismatched = reconcile.check(conn, alpaca)
        cash = reconcile.check_cash(conn, alpaca)
        # Only reached when every step ran, so the website's "updated" time
        # is the last time the data was fully brought up to date.
        runlog.record(conn, mismatched, cash, unmatched)
    finally:
        conn.close()

    if not unmatched and not mismatched and not cash:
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
    print("The new data is saved and the summaries are rebuilt. See CLAUDE.md, "
          "'When the nightly job says the data needs a look'.")
    return NEEDS_A_LOOK


if __name__ == "__main__":
    sys.exit(main())
