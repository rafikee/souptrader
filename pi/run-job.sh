#!/bin/bash
# Runs one souptrader job on the Pi, inside the same image the dashboard runs.
#
# Installed by hand at /home/rafikee/dev/souptrader/run-job.sh and called from
# the rafikee crontab. This copy in the repo is the source; after changing it:
#   scp pi/run-job.sh baradapi:dev/souptrader/run-job.sh
#
# The dashboard container has no secrets and cannot write the database. A job
# container gets both, but only for the minute it runs: it is started as uid
# 1000 (the owner of the data files) with .env mounted in.
#
# A job gets its own keys if .env.<job> exists next to .env. The screener only
# reads prices, so .env.screener holds keys that cannot trade the live account.
#
# Exits with the job's exit code, and sends an ntfy alert when that is not 0.
# Exit code 3 from the nightly P&L job means "it ran, but the data needs a look"
# (see src/pnl/nightly.py); that alert goes out at normal priority, because it
# fires at 01:00 and repeats every night until someone fixes the data.
#
# The swing job (added 2026-12-20) is the live swing bot from the private repo rafikee/swing: its own private image,
# its keys and settings from .env.swing passed as environment variables, and a longer timeout because each run waits
# for its decision time (10 minutes before the close). It writes its own swing_ tables in data/souptrader.db.
#
# If ~/.config/souptrader/kuma-push-url-<job> exists, that Uptime Kuma push
# monitor is pinged on every run, whatever the exit code. Kuma is there to
# notice a job that never started; ntfy already covers one that ran and failed.

set -u

JOB="${1:-}"
BASE=/home/rafikee/dev/souptrader
IMAGE=ghcr.io/rafikee/souptrader:latest
NTFY_URL_FILE=/home/rafikee/.config/souptrader/ntfy-url
KUMA_URL_FILE="/home/rafikee/.config/souptrader/kuma-push-url-$JOB"

LIMIT=30m
ENV_MODE=mount
case "$JOB" in
  alpaca-update) CMD='python -m src.pnl.nightly' ;;
  screener)      CMD='python src/screener/main_v2.py' ;;
  swing)         CMD='python -m swing.live.run'; IMAGE=ghcr.io/rafikee/swing:latest; LIMIT=120m; ENV_MODE=vars ;;
  *) echo "usage: $0 alpaca-update|screener|swing" >&2; exit 2 ;;
esac

ENV_FILE="$BASE/.env"
[ -f "$BASE/.env.$JOB" ] && ENV_FILE="$BASE/.env.$JOB"

mkdir -p "$BASE/logs"
LOG="$BASE/logs/$JOB.log"
OUT="$(mktemp)"
trap 'rm -f "$OUT"' EXIT

run() {
  echo "===== $JOB started $(date) ====="
  echo "keys from $(basename "$ENV_FILE")"
  # Coolify already pulls this tag on every deploy. Pulling here as well keeps
  # the jobs current even if a deploy was skipped, and costs nothing when the
  # image has not changed.
  docker pull -q "$IMAGE" || echo "docker pull failed, running the image already on disk"
  # The fixed name stops two runs of the same job from overlapping.
  if [ "$ENV_MODE" = vars ]; then ENV_ARGS=(--env-file "$ENV_FILE"); else ENV_ARGS=(-v "$ENV_FILE:/app/.env:ro"); fi
  timeout "$LIMIT" docker run --rm --name "souptrader-$JOB" \
    --user 1000:1000 \
    -e TZ=America/Los_Angeles \
    -e PYTHONUNBUFFERED=1 \
    -v "$BASE/data:/app/data" \
    -v "$BASE/logs:/app/logs" \
    "${ENV_ARGS[@]}" \
    "$IMAGE" sh -c "$CMD"
}

run > "$OUT" 2>&1
RC=$?

if [ "$RC" -eq 124 ]; then
  # timeout stopped the docker client, not the container.
  docker rm -f "souptrader-$JOB" >/dev/null 2>&1
  echo "Job ran longer than $LIMIT and was stopped." >> "$OUT"
fi
echo "===== $JOB finished $(date), exit code $RC =====" >> "$OUT"
echo >> "$OUT"

cat "$OUT" >> "$LOG"
# Keep the log from growing without limit.
tail -n 20000 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"

if [ -s "$KUMA_URL_FILE" ]; then
  curl -fsS --max-time 15 -G "$(cat "$KUMA_URL_FILE")" \
    --data-urlencode "status=up" --data-urlencode "msg=ran, exit code $RC" >/dev/null 2>&1 || true
fi

if [ "$RC" -ne 0 ] && [ -s "$NTFY_URL_FILE" ]; then
  if [ "$RC" -eq 3 ] && [ "$JOB" = "alpaca-update" ]; then
    TITLE="souptrader: the P&L data needs a look"
    PRIORITY=default
    TAGS=mag
  else
    TITLE="souptrader: $JOB failed (exit $RC)"
    PRIORITY=high
    TAGS=rotating_light
  fi
  curl -fsS --max-time 15 -X POST "$(cat "$NTFY_URL_FILE")" \
    -H "Title: $TITLE" \
    -H "Priority: $PRIORITY" \
    -H "Tags: $TAGS" \
    -d "$(tail -n 14 "$OUT" | cut -c1-300)" >/dev/null 2>&1 || true
fi

exit "$RC"
