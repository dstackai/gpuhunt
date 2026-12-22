from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx2
import pytest

from gpuhunt._internal.http import HTTPClient, retry
from tests.http_mock import HTTPMock

URL = "https://api.test/items"


class TestRetry:
    def test_returns_result_without_retrying(self, http_mock: HTTPMock):
        http_mock.get(URL, json={"ok": True})
        sleeps: list[float] = []
        assert _get_with_retry(retries=3, backoff_factor=1, sleeps=sleeps) == {"ok": True}
        assert http_mock.call_count == 1
        assert sleeps == []

    @pytest.mark.parametrize("status_code", [429, 503])
    def test_retries_retryable_statuses(self, http_mock: HTTPMock, status_code: int):
        http_mock.get(URL, response_list=[{"status_code": status_code}, {"json": {"ok": True}}])
        assert _get_with_retry(retries=1, backoff_factor=1, sleeps=[]) == {"ok": True}
        assert http_mock.call_count == 2

    @pytest.mark.parametrize("status_code", [404, 501])
    def test_raises_other_statuses_immediately(self, http_mock: HTTPMock, status_code: int):
        http_mock.get(URL, status_code=status_code)
        with pytest.raises(httpx2.HTTPStatusError):
            _get_with_retry(retries=3, backoff_factor=1, sleeps=[])
        assert http_mock.call_count == 1

    @pytest.mark.parametrize("exc", [httpx2.ConnectError, httpx2.ReadTimeout])
    def test_retries_transport_errors(self, http_mock: HTTPMock, exc: type[Exception]):
        http_mock.get(URL, response_list=[{"exc": exc}, {"json": {"ok": True}}])
        assert _get_with_retry(retries=1, backoff_factor=1, sleeps=[]) == {"ok": True}

    def test_raises_last_error_when_out_of_retries(self, http_mock: HTTPMock):
        http_mock.get(URL, response_list=[{"status_code": 500}, {"status_code": 502}])
        with pytest.raises(httpx2.HTTPStatusError) as e:
            _get_with_retry(retries=2, backoff_factor=1, sleeps=[])
        assert e.value.response.status_code == 502
        assert http_mock.call_count == 3

    def test_waits_for_retry_after_seconds(self, http_mock: HTTPMock):
        http_mock.get(
            URL,
            response_list=[
                {"status_code": 500, "headers": {"Retry-After": "7"}},
                {"status_code": 503, "headers": {"Retry-After": "3"}},
                {"json": {}},
            ],
        )
        sleeps: list[float] = []
        _get_with_retry(retries=2, backoff_factor=1, sleeps=sleeps)
        assert sleeps == [7, 3]

    def test_waits_for_retry_after_date(self, http_mock: HTTPMock):
        retry_at = datetime.now(UTC) + timedelta(seconds=60)
        http_mock.get(
            URL,
            response_list=[
                {"status_code": 429, "headers": {"Retry-After": format_datetime(retry_at)}},
                {"json": {}},
            ],
        )
        sleeps: list[float] = []
        _get_with_retry(retries=1, backoff_factor=1, sleeps=sleeps)
        assert 50 < sleeps[0] <= 60

    @pytest.mark.parametrize(
        "retry_after",
        ["0", "soon", format_datetime(datetime.now(UTC) - timedelta(seconds=60))],
    )
    def test_backs_off_without_positive_retry_after(self, http_mock: HTTPMock, retry_after: str):
        response = {"status_code": 429, "headers": {"Retry-After": retry_after}}
        http_mock.get(URL, response_list=[response, response, {"json": {}}])
        sleeps: list[float] = []
        _get_with_retry(retries=2, backoff_factor=1, sleeps=sleeps)
        assert sleeps == [0, 2]

    def test_waits_for_retry_after_up_to_max(self, http_mock: HTTPMock):
        response = {"status_code": 429, "headers": {"Retry-After": "5"}}
        http_mock.get(URL, response_list=[response, {"json": {}}])
        sleeps: list[float] = []
        _get_with_retry(retries=1, backoff_factor=1, sleeps=sleeps, max_retry_after=5)
        assert sleeps == [5]

    @pytest.mark.parametrize(
        ["retry_after", "max_retry_after"],
        [("6", 5), ("86400", None)],
    )
    def test_raises_if_retry_after_exceeds_max(
        self, http_mock: HTTPMock, retry_after: str, max_retry_after: float | None
    ):
        response = {"status_code": 429, "headers": {"Retry-After": retry_after}}
        http_mock.get(URL, response_list=[response, {"json": {}}])
        sleeps: list[float] = []
        with pytest.raises(httpx2.HTTPStatusError):
            _get_with_retry(
                retries=1, backoff_factor=1, sleeps=sleeps, max_retry_after=max_retry_after
            )
        assert http_mock.call_count == 1
        assert sleeps == []

    def test_backs_off_like_urllib3(self, http_mock: HTTPMock):
        http_mock.get(URL, status_code=503)
        sleeps: list[float] = []
        with pytest.raises(httpx2.HTTPStatusError):
            _get_with_retry(retries=8, backoff_factor=2, sleeps=sleeps)
        assert sleeps == [0, 4, 8, 16, 32, 64, 120, 120]


def _get_with_retry(
    *,
    retries: int,
    backoff_factor: float,
    sleeps: list[float],
    max_retry_after: float | None = None,
) -> dict:
    def get() -> dict:
        response = client.get(URL)
        response.raise_for_status()
        return response.json()

    kwargs = {} if max_retry_after is None else {"max_retry_after": max_retry_after}
    with HTTPClient(timeout=5) as client:
        return retry(
            get, retries=retries, backoff_factor=backoff_factor, sleep=sleeps.append, **kwargs
        )
