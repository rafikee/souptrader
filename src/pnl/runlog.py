"""Records each finished run of the nightly job, so the website can say how
fresh its numbers are and whether the checks passed.

A row is written when the job got through every step: exit 0, or exit 3 (saved,
but something needs a look). A run that failed partway writes nothing, so the
newest row is always the last time the data was fully brought up to date, and
the website calls the data stale when that row is more than a day and a half old.
"""

from datetime import datetime, timezone

RUNS_SCHEMA = """
CREATE TABLE IF NOT EXISTS pnl_runs (
    ran_at TEXT PRIMARY KEY,        -- when the run finished, UTC
    status TEXT NOT NULL,           -- 'ok' or 'needs a look'
    positions_ok INTEGER NOT NULL,  -- share counts match Alpaca's
    cash_ok INTEGER NOT NULL,       -- cash adds up to Alpaca's balance
    matched_ok INTEGER NOT NULL,    -- every sell was matched to shares
    details TEXT                    -- what the checks reported, one per line
)
"""


def record(conn, mismatched, cash, unmatched, now=None):
    """Store the outcome of a finished run. Each argument is that check's list
    of findings, empty when it passed."""
    now = now or datetime.now(timezone.utc)
    problems = list(mismatched) + list(cash) + list(unmatched)
    conn.execute(RUNS_SCHEMA)
    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO pnl_runs "
            "(ran_at, status, positions_ok, cash_ok, matched_ok, details) VALUES (?, ?, ?, ?, ?, ?)",
            (now.strftime("%Y-%m-%dT%H:%M:%SZ"),
             "needs a look" if problems else "ok",
             int(not mismatched), int(not cash), int(not unmatched),
             "\n".join(str(p) for p in problems) or None))
