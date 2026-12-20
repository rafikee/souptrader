-- The schema of data/souptrader.db, exactly as the live database on the Pi has it.
--
-- Three uses:
--   * the tests build their databases from this file, so they run against the
--     real schema and not a copy that can drift
--   * tests/test_schema.py checks that the tables the jobs create for
--     themselves (round_trips, screener_*) still match what is written here
--   * `sqlite3 new.db < schema.sql` makes an empty database with the right shape
--
-- It is a dump, not a migration. After changing the live schema, write it again:
--   ssh baradapi "sqlite3 -readonly ~/dev/souptrader/data/souptrader.db .schema"
-- and keep this header. Leave out sqlite_sequence, which sqlite makes itself.

CREATE TABLE "funds"   (
  "id" TEXT NOT NULL PRIMARY KEY,
  "type" TEXT,
  "date" DATE,
  "amount" DECIMAL(12,2),
  "platform" TEXT
, owner TEXT);

CREATE TABLE monthly_summary (
    month TEXT PRIMARY KEY,
    realized_profit REAL
);

CREATE TABLE pnl_runs (
    ran_at TEXT PRIMARY KEY,        -- when the run finished, UTC
    status TEXT NOT NULL,           -- 'ok' or 'needs a look'
    positions_ok INTEGER NOT NULL,  -- share counts match Alpaca's
    cash_ok INTEGER NOT NULL,       -- cash adds up to Alpaca's balance
    matched_ok INTEGER NOT NULL,    -- every sell was matched to shares
    details TEXT                    -- what the checks reported, one per line
);

CREATE TABLE quarterly_summary (
    quarter TEXT PRIMARY KEY,
    realized_profit REAL);

CREATE TABLE round_trips (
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
    platform TEXT
, owner TEXT, strategy TEXT);

CREATE TABLE screener_list (
        run_date TEXT NOT NULL,
        screener_version TEXT NOT NULL,
        ticker TEXT NOT NULL,
        company TEXT,
        sector TEXT,
        industry TEXT,
        country TEXT,
        market_cap REAL,
        price REAL,
        change REAL,                     -- the day's move as a fraction: 0.012 is +1.2%
        volume REAL,
        score REAL,
        rs REAL,
        vol_ratio REAL,
        base_depth REAL,
        tightness REAL,
        vol_dryup INTEGER,
        vol_surge INTEGER,
        near_pivot INTEGER,
        conds_met INTEGER,
        sharia TEXT,
        PRIMARY KEY (ticker, run_date, screener_version)
    );

CREATE TABLE screener_runs (
        run_date TEXT NOT NULL,          -- the trading day the list is for
        screener_version TEXT NOT NULL,
        market_status TEXT,
        note TEXT,                       -- set when the list is incomplete
        PRIMARY KEY (run_date, screener_version)
    );

CREATE TABLE screener_signals (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ticker TEXT NOT NULL,
        screener_version TEXT NOT NULL,
        signal_date TEXT NOT NULL,
        entry_date TEXT,
        entry_price REAL,
        exit_signal_date TEXT,
        exit_date TEXT,
        exit_price REAL,
        return_pct REAL
    );

CREATE TABLE screener_tracker (
        ticker TEXT NOT NULL,
        date TEXT NOT NULL,
        close_price REAL,
        score REAL,
        screener_version TEXT NOT NULL,
        PRIMARY KEY (ticker, date, screener_version)
    );

CREATE TABLE "swings_funding"   (
  "id" TEXT NOT NULL PRIMARY KEY,
  "flow" TEXT,
  "date" DATE,
  "amount" DECIMAL(12,2),
  "platform" TEXT
);

CREATE TABLE "trades"    (
  "id" TEXT NOT NULL PRIMARY KEY,
  "side" TEXT,
  "filled_time" DATETIME,
  "amount" DECIMAL(12,4),
  "qty" DECIMAL(14,4),
  "price" DECIMAL(14,4),
  "platform" TEXT,
  "status" TEXT,
  "category" TEXT,
  "symbol" TEXT,
  "asset_class" TEXT,
  "description" TEXT
, owner TEXT, strategy TEXT);

CREATE TABLE yearly_stock_pnl (
    ticker TEXT,
    year INTEGER,
    profit REAL,
    PRIMARY KEY (ticker, year)
);

CREATE TABLE yearly_summary (
    year INTEGER PRIMARY KEY,
    realized_profit REAL,
    options_profit REAL,
    total_fees REAL,
    total_dividends REAL,
    total_trades_closed INTEGER,
    win_rate REAL,
    avg_trade_duration REAL,
    avg_profit_per_trade REAL,
    avg_position_size REAL,
    simple_avg_return REAL,
    position_weighted_return REAL,
    avg_winning_position_size REAL,
    avg_winning_return_pct REAL,
    avg_losing_position_size REAL,
    avg_losing_return_pct REAL
);
