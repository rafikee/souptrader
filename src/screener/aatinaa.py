"""Aatinaa API: is a stock sharia compliant?

`sharia_status` returns one of:

  COMPLIANT     aatinaa passes it
  QUESTIONABLE  aatinaa fails it overall, but the debt, securities and interest
                tests all pass
  FAILED        at least one of those tests fails
  UNKNOWN       aatinaa does not cover this stock

UNKNOWN is an answer about the stock, and it stays the same from day to day. It
is never used for "aatinaa could not be reached": that raises
ShariaLookupError, so an outage cannot pass for a list of unknown stocks, which
the tracker would then buy.
"""

import time

from requests import RequestException, post

URL = 'https://api.aatinaa.co/graphql'
TIMEOUT_SECONDS = 15

QUERY = """query getStockDetail($ticker: String!) {
  getStockDetail(ticker: $ticker) {
    ticker
    interestBearingDebtStatus
    interestBearingSecuritiesStatus
    interestVsRevenueStatus
    shariaCompliantStatus
  }
}
"""


class ShariaLookupError(RuntimeError):
    pass


def sharia_status(ticker, attempts=3):
    body = {"operationName": "getStockDetail", "variables": {"ticker": ticker}, "query": QUERY}
    last = None
    for attempt in range(attempts):
        if attempt:
            time.sleep(2 * attempt)
        try:
            response = post(URL, json=body, timeout=TIMEOUT_SECONDS)
            response.raise_for_status()
            answer = response.json()
        except (RequestException, ValueError) as error:
            last = f"{type(error).__name__}: {error}"
            continue

        detail = (answer.get('data') or {}).get('getStockDetail')
        if detail is None:
            messages = [str(e.get('message', '')) for e in answer.get('errors') or []]
            if any('not found' in message.lower() for message in messages):
                return "UNKNOWN"
            last = f"unexpected answer: {str(answer)[:200]}"
            continue

        if detail.get('shariaCompliantStatus') == 'PASSED':
            return "COMPLIANT"
        if (detail.get('interestBearingDebtStatus') == 'PASSED'
                and detail.get('interestBearingSecuritiesStatus') == 'PASSED'
                and detail.get('interestVsRevenueStatus') == 'PASSED'):
            return "QUESTIONABLE"
        return "FAILED"

    raise ShariaLookupError(f"aatinaa lookup for {ticker} failed after {attempts} attempts. "
                            f"Last error: {last}")
