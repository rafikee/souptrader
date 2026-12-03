"""Read-only access to the Alpaca trading API. Only ever sends GET requests."""

import time
from datetime import datetime, timedelta

import requests

BASE_URL = "https://api.alpaca.markets"


class AlpacaError(RuntimeError):
    pass


class Alpaca:
    def __init__(self, key_id, secret_key):
        if not key_id or not secret_key:
            raise AlpacaError("APCA_API_KEY_ID and APCA_API_SECRET_KEY are not set (is .env mounted?)")
        self._headers = {
            "APCA-API-KEY-ID": key_id,
            "APCA-API-SECRET-KEY": secret_key,
            "Accept": "application/json",
        }

    def get(self, path, **params):
        """GET one page. Retries a dropped connection, a 429 and a 5xx; any other
        failure raises with Alpaca's own message, so a bad key reads as a bad key."""
        last = None
        for attempt in range(4):
            if attempt:
                time.sleep(2 * attempt)
            try:
                response = requests.get(BASE_URL + path, headers=self._headers,
                                        params=params, timeout=30)
            except requests.RequestException as error:
                last = f"{type(error).__name__}: {error}"
                continue
            if response.status_code == 429 or response.status_code >= 500:
                last = f"HTTP {response.status_code}: {response.text[:200]}"
                continue
            if response.status_code != 200:
                raise AlpacaError(f"Alpaca answered {path} with HTTP {response.status_code}: "
                                  f"{response.text[:300]}")
            return response.json()
        raise AlpacaError(f"Alpaca {path} failed after 4 attempts. Last error: {last}")

    def orders(self):
        """Every order the account has ever had, in any state, newest first.

        Alpaca returns at most 500 per request, so this walks back through time
        with `until`. A few requests cover years of history, which is why the
        job reads all of it every night instead of only the newest page.
        """
        seen, result, until = set(), [], None
        while True:
            params = {"status": "all", "limit": 500, "direction": "desc"}
            if until:
                params["until"] = until
            page = self.get("/v2/orders", **params)
            fresh = [order for order in page if order["id"] not in seen]
            if not fresh:
                return result
            seen.update(order["id"] for order in fresh)
            result.extend(fresh)
            # The legs of a bracket order share one submitted_at. Step back to
            # just after the oldest one on this page, so a leg that fell on the
            # far side of the page boundary is still returned; `seen` drops the
            # repeats.
            oldest = min(order["submitted_at"] for order in page)
            edge = datetime.fromisoformat(oldest.replace("Z", "+00:00")) + timedelta(milliseconds=1)
            until = edge.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    def activities(self, activity_types):
        """Every account activity of the given types (a comma-separated string)."""
        result, token = [], None
        while True:
            params = {"activity_types": activity_types, "page_size": 100}
            if token:
                params["page_token"] = token
            page = self.get("/v2/account/activities", **params)
            result.extend(page)
            if len(page) < 100:
                return result
            token = page[-1]["id"]

    def positions(self):
        return self.get("/v2/positions")

    def account(self):
        return self.get("/v2/account")
