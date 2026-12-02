# souptrader

Two halves that share one repo and one SQLite database on the baradapi Pi (`ssh baradapi`):

1. **The dashboard**, a Dash app at **https://trade.barada.dev**. It is public on purpose and
   has no login. It runs in a container on the Pi through Coolify.
2. **Cron jobs** on the Pi that update the database and run the stock screeners.

Edit code in this checkout on the Mac mini and deploy from here. **Do not edit on the Pi.**

## Dashboard: `git push` to `main` is the deploy

GitHub Actions builds a `linux/arm64` image on a native arm runner, pushes it to
`ghcr.io/rafikee/souptrader:latest`, and calls the Coolify API, which pulls the image and
restarts the container. Moved off Pi-side source builds on 2026-12-01.

```bash
~/.claude/skills/newapp/scripts/watch-deploy.sh souptrader
~/.claude/skills/newapp/scripts/verify-app.sh souptrader zbyslycrbnilyjaybs0pzg65 8050 trade.barada.dev
gh workflow run build-and-deploy -R rafikee/souptrader   # deploy with no code change
```

Run `verify-app.sh` from inside this repo. A 200 from the URL proves nothing on a redeploy,
because the container being replaced answers 200 too. The digest checks are what count.

**Never `docker build` on the Pi.** Source builds peg its load past 20 and drop SSH.

| | |
|---|---|
| Public URL | `https://trade.barada.dev` |
| Image | `ghcr.io/rafikee/souptrader:latest` (public) |
| Coolify app UUID | `zbyslycrbnilyjaybs0pzg65` (project "Soup Trader") |
| Ports | host `8050` → container `8050` |
| Data | bind mount `/home/rafikee/dev/souptrader/data` → `/app/data` |
| Runs as | `app`, uid 10001, under gunicorn |

The deploy call in `.github/workflows/build.yml` is a **POST**. Coolify 4.7 answers a GET on
`/api/v1/deploy` with 405.

### What keeps the public dashboard harmless

The site is open to anyone, so the container is built so that it cannot do damage. Keep all
four of these true:

- **No secrets in the container.** No `.env`, no `service_account.json`, no API keys in
  Coolify env vars. The Alpaca keys are for the live account. The dashboard only reads the
  database and needs none of them.
- **It cannot write the database.** Coolify mounts have no read-only option, so this is done
  with file ownership: the data files on the Pi belong to uid 1000 and the dashboard runs as
  uid 10001, which can read `souptrader.db` (0644) and nothing more. Do not change the
  container user to 1000 and do not loosen permissions on `data/`.
- **gunicorn, never the Flask dev server with `debug=True`.** That exposed the Werkzeug
  debugger on the public URL until 2026-12-01.
- **No page that starts a process or calls a paid API.** The Backtest and Download pages were
  removed for this reason.

The image is public too. `.dockerignore` keeps `.env`, `service_account.json` and the
databases out of it even when someone builds from a checkout that has them.

## Cron jobs: still run from a checkout on the Pi

As of 2026-12-01 the jobs are **not** updated by a push. They run from
`~/dev/souptrader` on the Pi, in a venv built on the Pi's system Python (3.11), from the
`rafikee` user's crontab (Pi time is America/Los_Angeles):

| When | Script | What it does |
|---|---|---|
| 01:00 daily | `src/scripts/run_alpaca_update.sh` | pulls fills, fees and transfers from Alpaca into `data/souptrader.db`, then rebuilds the summary tables |
| 17:00 Mon–Fri | `src/scripts/run_screener.sh` | v1 screener (trend template) → Google Sheet + tracker tables |
| 17:05 Mon–Fri | `src/scripts/run_screener_v2.sh` | v2 screener (CANSLIM) → Google Sheet + tracker tables |
| 03:00 Sunday | `src/scripts/backup_to_nas.sh` | copies the DB to the NAS (broken, see below) |

Logs are in `~/dev/souptrader/logs/` on the Pi. **The wrapper scripts print "completed"
whether or not the Python script failed**, so read the log body, not the last line.

These exist only on the Pi and are not in git: `data/souptrader.db`, `.env` (live Alpaca
keys, Databento key), `src/screener/service_account.json` (Google Sheets), the venv, and
`data/backtest_data/`. The Pi's nightly restic backup covers `/home/rafikee/dev`, so they are
backed up.

## Where things stand (2026-12-01)

Done: the dashboard is on the GHCR pipeline, hardened, and verified. The Pi's uncommitted
work (regenerated `requirements.txt`, `execution_layer_v0_plan.md`) is merged into `main`.

Known broken, not yet fixed:

- **Both screeners have failed on every run since 2026-09-30** with a 403 from finviz. The
  cause is the User-Agent that `finvizfinance==1.2.0` sends (Chrome 81). The same URL returns
  200 with a current browser User-Agent. finviz also now redirects `screener.ashx` to
  `/screener/stocks`. Plan: upgrade to finvizfinance 1.7.x and test on the Pi, because the
  screeners depend on exact column names (`Ticker`, `Market Cap`, `Volume`, `Price`,
  `Change`, `P/E`, `No.`). Alpaca cannot replace finviz here: it has no fundamentals.
- **The tracker never closes signals when a run returns zero tickers**
  (`src/screener/tracker.py` returns early). 36 v1 and 1 v2 signals are stuck open at stale
  prices, and the Screener Performance page shows them as open positions. When the screeners
  come back they will be closed at September prices unless they are closed out first.
- **The v1 screener stopped recording on 2026-07-14**, eleven weeks before the 403 started.
  Its log is overwritten on every run, so the reason is unknown.
- **The Sunday NAS backup fails every run.** It targets `192.168.0.16` and the Pi is now on
  `192.168.68.x`. It is redundant with restic.
- **Backtesting is dead.** The Pi's venv has no pyarrow or databento, and `requirements.txt`
  does not list them. The dashboard pages for it are gone; `src/backtesting/` is still here.

Not decided yet:

- Whether the cron jobs move into the image (host crontab runs `docker run --rm --user
  1000:1000 ghcr.io/rafikee/souptrader:latest ...` with `data/`, `.env` and
  `service_account.json` mounted, and `TZ=America/Los_Angeles` set because the tracker
  stamps local dates) or stay as a checkout that gets pulled on deploy.
- Whether v1 is still wanted, or only v2.
- Whether cron failures should alert through ntfy, the way the restic jobs do.

Leftovers on the Pi, for the cleanup step:

- `venv.broken-py313-20260501/` (525 MB), `requirements.txt.before-rebuild-20260501`,
  `.claude/settings.local.json`, `data/souptrade.backup.db`, and an empty
  `/mnt/usb/backtest_data`. Whether the live `venv/` goes too depends on where the cron jobs
  end up.
- `~/souptrader-pre-delete.db`, a copy of the database taken on 2026-12-01 just before the
  old Coolify app was deleted. Safe to remove once nobody misses anything.

The old source-build Coolify app (`r92l6cqttqj95to12h0jiv0x`), its image and the GitHub push
webhook that fed it were all deleted on 2026-12-01. If that UUID shows up anywhere, it is a
stale reference.

## Design docs

`trading_engine.md` is the long-term design for a swing trading system.
`execution_layer_v0_plan.md` is an unimplemented plan for placing paper orders through
Alpaca. Neither describes code that exists yet beyond the screeners and the accounting job.
