import pytest
import requests

import aatinaa


class Answer:
    def __init__(self, payload, status=200):
        self._payload, self.status_code = payload, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def detail(overall, debt="PASSED", securities="PASSED", revenue="PASSED"):
    return Answer({"data": {"getStockDetail": {
        "ticker": "ABC", "shariaCompliantStatus": overall, "interestBearingDebtStatus": debt,
        "interestBearingSecuritiesStatus": securities, "interestVsRevenueStatus": revenue}}})


NOT_COVERED = Answer({"errors": [{"message": "Symbol or company not found"}],
                      "data": {"getStockDetail": None}})


@pytest.fixture
def answers(monkeypatch):
    """Make aatinaa.post return (or raise) the queued items, one per call."""
    class Queue(list):
        pass

    queue, calls = Queue(), []

    def post(url, json, timeout):
        calls.append(timeout)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(aatinaa, "post", post)
    monkeypatch.setattr(aatinaa.time, "sleep", lambda seconds: None)
    queue.calls = calls
    return queue


def test_statuses(answers):
    answers += [detail("PASSED"), detail("FAILED"), detail("FAILED", securities="FAILED")]
    assert aatinaa.sharia_status("ABC") == "COMPLIANT"
    assert aatinaa.sharia_status("ABC") == "QUESTIONABLE"
    assert aatinaa.sharia_status("ABC") == "FAILED"


def test_stock_aatinaa_does_not_cover_is_unknown(answers):
    answers += [NOT_COVERED]
    assert aatinaa.sharia_status("ZZZZ") == "UNKNOWN"


def test_every_request_has_a_timeout(answers):
    answers += [detail("PASSED")]
    aatinaa.sharia_status("ABC")
    assert answers.calls == [aatinaa.TIMEOUT_SECONDS]


def test_a_blip_is_retried(answers):
    answers += [requests.ConnectionError("reset"), Answer({}, status=502), detail("PASSED")]
    assert aatinaa.sharia_status("ABC") == "COMPLIANT"


def test_an_outage_raises_and_is_never_unknown(answers):
    answers += [requests.Timeout("slow"), Answer({}, status=503), Answer({"data": None})]
    with pytest.raises(aatinaa.ShariaLookupError, match="ABC"):
        aatinaa.sharia_status("ABC")
