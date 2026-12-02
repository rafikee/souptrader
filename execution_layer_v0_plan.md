# Execution Layer v0 — Alpaca Paper Order Primitive

> Phase 0 plan. Not yet implemented. Retires the Phase 0 checklist item in
> `trading_engine.md` §17: *"Smoke test: place and cancel a paper order through
> the code."*

## Context

`trading_engine.md` describes a swing trading system built in phases. Phase 0
plumbing is largely in place:

- `alpaca-py` is already used **read-only** in `src/screener/main.py`,
  `src/screener/main_v2.py`, `src/backtesting/download_bars.py`, and
  `src/backtesting/backtest_intraday.py` via `StockHistoricalDataClient`.
  (Note: the SDK is imported but **not declared** in `requirements.txt` —
  this plan fixes that.)
- `src/alpaca_update_db.py` pulls **closed** live-account orders/fills/fees
  via raw `requests` into `data/souptrader.db` for accounting.
- SQLite schema (`trades`, `funds`, summaries) is initialised by `src/setup_db.py`.
- Backtest engine replays strategies on parquet intraday bars.
- `.env` + `python-dotenv` is the config convention; `APCA_API_KEY_ID` /
  `APCA_API_SECRET_KEY` (live account) are read in five different modules.
- `README.md` instructs `cp .env.example .env`, but `.env.example` does not
  currently exist — this plan creates it.

**The missing primitive blocking every downstream phase is the ability to
place and manage paper orders from code.** Nothing in the repo currently uses
`TradingClient`, `place_order`, or any write-path Alpaca endpoint. Until that
exists, every Phase 1+ milestone (pivot breakout entries, bracket stops, exit
manager, approval queue) cannot be wired up end-to-end.

This change introduces that primitive behind the pluggable Broker interface
called out in `trading_engine.md` §11, plus a smoke test that proves it on
paper.

## Shape of the change

```
                 existing .env (APCA_API_*)  ← untouched (live, accounting)
                 +  APCA_API_PAPER_KEY_ID / _SECRET_KEY  ← new (paper, write)
                                    │
                                    ▼
          ┌──────────────────────────────────────────┐
          │ src/execution/                           │
          │                                          │
          │   models.py         ┌── TradeTicket      │
          │                     └── OrderStatus      │
          │                                          │
          │   broker.py   ── abstract Broker ───┐    │
          │                                     │    │
          │   alpaca_broker.py  ── AlpacaBroker(mode='paper')
          │         │                                │
          │         └─► alpaca-py TradingClient      │
          │                                          │
          │   smoke_test.py  ── CLI entry point      │
          └──────────────────────────────────────────┘
                                    │
                                    ▼
                  logs/execution.log   (step-by-step audit)

   Untouched: alpaca_update_db.py, setup_db.py, screener/*, backtesting/*,
              data/souptrader.db schema.
```

Flow of the smoke test:

```
 smoke_test.py → AlpacaBroker.place_bracket(ticket)
                   ↓
               TradingClient (paper endpoint)
                   ↓
 smoke_test.py ← order_id, accepted
                   ↓ poll (get_order) until status in {accepted, new}
                   ↓
              AlpacaBroker.cancel(order_id)
                   ↓
 smoke_test.py ← cancelled → log → exit 0
```

## Files to add / modify

### Add

- `src/execution/__init__.py` — empty package marker.
- `src/execution/models.py`
  - `@dataclass TradeTicket` with: `symbol: str`, `qty: int`,
    `entry_type: Literal["market","limit"]`, `limit_price: float | None`,
    `stop_price: float`, `take_profit_price: float | None`,
    `time_in_force: Literal["day","gtc"] = "day"`,
    `client_order_id: str | None = None`,
    `mode: Literal["paper","live"] = "paper"`.
  - `class OrderStatus(str, Enum)` mirroring the subset we care about:
    `NEW`, `ACCEPTED`, `PARTIALLY_FILLED`, `FILLED`, `CANCELED`,
    `REJECTED`, `EXPIRED`, `PENDING_CANCEL`, `PENDING_NEW`. Use strings
    exactly as `alpaca-py` returns (lowercase).
  - `@dataclass BrokerOrder` — thin reply type: `order_id`,
    `client_order_id`, `symbol`, `qty`, `filled_qty`,
    `status: OrderStatus`, `submitted_at`, raw dict.
- `src/execution/broker.py`
  - `class Broker(abc.ABC)` with four abstract methods:
    - `place_bracket(ticket: TradeTicket) -> BrokerOrder`
    - `get_order(order_id: str) -> BrokerOrder`
    - `list_open(symbol: str | None = None) -> list[BrokerOrder]`
    - `cancel(order_id: str) -> None`
- `src/execution/alpaca_broker.py`
  - `class AlpacaBroker(Broker)`.
  - Constructor accepts `mode: Literal["paper","live"] = "paper"`; raises
    `NotImplementedError` if `mode == "live"` for now. The branch exists so
    the mode flag is real per `trading_engine.md` §11.
  - Reads `APCA_API_PAPER_KEY_ID` / `APCA_API_PAPER_SECRET_KEY` from env
    for paper mode.
  - Instantiates `alpaca.trading.client.TradingClient(key, secret, paper=True)`.
  - `place_bracket` constructs `LimitOrderRequest` (or `MarketOrderRequest`)
    with `order_class=OrderClass.BRACKET`, `stop_loss=StopLossRequest(...)`,
    `take_profit=TakeProfitRequest(...)`,
    `time_in_force=TimeInForce.DAY|GTC`. Alpaca does not accept
    market + bracket universally — enforce `entry_type="limit"` when
    `order_class=bracket`. One-line comment is enough.
  - `get_order` / `cancel` / `list_open` delegate to
    `TradingClient.get_order_by_id`, `cancel_order_by_id`,
    `get_orders(GetOrdersRequest(status="open"))`.
  - Translate `alpaca-py` enum replies into our `OrderStatus` / `BrokerOrder`.
  - No retry/backoff beyond what `alpaca-py` provides.
- `src/execution/smoke_test.py` — CLI entry, runnable as
  `python -m src.execution.smoke_test` or
  `python src/execution/smoke_test.py`. Use
  `PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))`
  to match the convention used throughout the repo. Log to
  `logs/execution.log` and `os.makedirs(..., exist_ok=True)` first —
  `logs/` is gitignored and may not exist on first run. Behaviour:
  1. Parse `--symbol` (default `SPY`), `--qty` (default `1`),
     `--bad-symbol` flag.
  2. Build a `TradeTicket` with a limit price well below market
     (hardcoded `1.00` — SPY will never trade at $1) so the entry won't
     fill, `stop_price=0.50`, `take_profit_price=500.0`,
     `time_in_force="day"`, `mode="paper"`,
     `client_order_id=f"smoke-{uuid4().hex[:8]}"`.
  3. `broker.place_bracket(ticket)` → log accepted + order_id.
  4. Poll `broker.get_order(order_id)` up to ~10× at 1s intervals until
     status is one of
     `new|accepted|pending_new|partially_filled|filled|rejected`.
  5. If status is terminal-success (`accepted` / `new`):
     `broker.cancel(order_id)`; re-poll until `canceled` or
     `pending_cancel`; log and exit 0.
  6. If rejected / error anywhere: log and exit 1.
  7. `--bad-symbol` short-circuits to submit with
     `symbol="NOTAREALTICKER"` and expects a non-zero exit + clear error
     log.
- `src/scripts/run_smoke_test.sh` — parallels `run_alpaca_update.sh`:
  ```bash
  #!/bin/bash
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  cd "$SCRIPT_DIR/../.."
  source venv/bin/activate
  python -m src.execution.smoke_test "$@"
  ```
  `chmod +x` after creation.
- `.env.example` at repo root — creates the file the README already
  references:
  ```
  # Live Alpaca (accounting / read-only, existing)
  APCA_API_KEY_ID=
  APCA_API_SECRET_KEY=

  # Paper Alpaca (execution layer, new — Phase 0)
  APCA_API_PAPER_KEY_ID=
  APCA_API_PAPER_SECRET_KEY=
  ```

### Modify

- `requirements.txt` — add `alpaca-py` pinned to a recent stable release
  (e.g. `alpaca-py==0.33.1`). The SDK is already imported in four modules
  but never declared; this makes those imports resolvable from a clean
  `pip install -r requirements.txt` too.
- `README.md` — append a "Paper execution smoke test" subsection under
  Usage:
  - one sentence on the new env vars,
  - the command `./src/scripts/run_smoke_test.sh`,
  - the expected outcome (order placed, cancelled, exit 0; check paper
    Alpaca UI).

### Untouched

`src/alpaca_update_db.py`, `src/setup_db.py`, `src/summary_update.py`,
`src/screener/*`, `src/backtesting/*`, `data/souptrader.db` schema,
`src/app.py`, `src/pages/*`. No new SQLite tables (`trading_engine.md` §12
— `orders` / `fills` belong in Phase 2).

## Implementation order

1. Add `alpaca-py` to `requirements.txt`; install into venv.
2. Create `src/execution/__init__.py`, `models.py`, `broker.py` (pure
   types + ABC; no network).
3. Create `src/execution/alpaca_broker.py` — thin adapter over
   `TradingClient`.
4. Create `src/execution/smoke_test.py` — CLI + polling loop.
5. Create `src/scripts/run_smoke_test.sh`; `chmod +x`.
6. Create `.env.example`; update `README.md`.
7. Run smoke test against a fresh paper account (see Verification).

Order matters: 2 and 3 have no side effects and can be validated by
`python -c "from src.execution.alpaca_broker import AlpacaBroker"` before
the smoke test. Step 1 must precede 3 or the import fails.

## Explicitly out of scope

- Live trading. `mode="live"` raises `NotImplementedError`.
- Persisting orders/fills to SQLite. Reuse of the existing `trades`
  reconciliation path comes in Phase 2.
- Any wiring to screener / backtester / decision engine.
- Retry/backoff, market-hours gating, partial-fill handling beyond what
  Alpaca itself returns.
- Pytest setup. The smoke test is the test. Formal test infra lands when
  there's a second module worth testing.
- Pydantic config. Stays stdlib `dataclasses` until the rest of the repo
  adopts pydantic.

## Verification

1. Create an Alpaca paper account; put keys in `.env` under
   `APCA_API_PAPER_KEY_ID` / `APCA_API_PAPER_SECRET_KEY` (live keys stay
   in their existing vars).
2. `pip install -r requirements.txt` in the venv.
3. Happy path (during market hours is fine but not required — limit far
   below market will sit open either way):
   ```
   ./src/scripts/run_smoke_test.sh
   ```
   Expected: `logs/execution.log` shows
   `placed order=<id> symbol=SPY qty=1` → `polled status=accepted`
   (or `new`) → `canceled` → `exit 0`. The order appears and disappears
   in the Alpaca paper web UI.
4. Failure path:
   ```
   ./src/scripts/run_smoke_test.sh --bad-symbol
   ```
   Expected: clear error logged (Alpaca rejects on submit), script exits
   non-zero, no open order left behind.
5. Sanity:
   `from src.execution.broker import Broker;
    from src.execution.alpaca_broker import AlpacaBroker;
    issubclass(AlpacaBroker, Broker)` → `True`.

Once this passes, the Phase 0 checklist item is retired and Phase 1
(screener hit → `TradeTicket` → email approval → fire through this
module) becomes a straight-line extension.
