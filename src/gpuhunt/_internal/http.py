import logging
import ssl
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TypeVar

import httpx2

from gpuhunt import version
from gpuhunt._internal.tls import get_default_ssl_context

logger = logging.getLogger(__name__)

USER_AGENT = f"gpuhunt/{version.__version__}"
RETRY_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

# The httpx2 default.
_DEFAULT_LIMITS = httpx2.Limits(max_connections=100, max_keepalive_connections=20)
# The urllib3 defaults.
_MAX_BACKOFF = 120
_DEFAULT_MAX_RETRY_AFTER = 6 * 60 * 60

T = TypeVar("T")


class HTTPClient(httpx2.Client):
    """
    The base class for gpuhunt's HTTP clients: an `httpx2.Client` with gpuhunt defaults.

    `timeout` is required: a number sets the connect, read, write, and pool timeouts, each of
    which limits one wait (e.g. for the next response bytes), not the whole request.
    `verify=True` trusts the system CA certificates, or the certifi bundle on systems without
    them (see `get_default_ssl_context()`). Requests send `User-Agent: gpuhunt/<version>` unless
    `headers` set another one. Redirects are not followed by default, as in httpx2.

    Mirrors `dstack._internal.utils.http.HTTPClient`; keep the two in step.
    """

    def __init__(
        self,
        *,
        base_url: str = "",
        headers: Mapping[str, str] | None = None,
        timeout: httpx2.Timeout | float | None,
        verify: ssl.SSLContext | bool = True,
        follow_redirects: bool = False,
        limits: httpx2.Limits = _DEFAULT_LIMITS,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            headers=_get_headers(headers),
            timeout=timeout,
            verify=_get_verify(verify, transport),
            follow_redirects=follow_redirects,
            limits=limits,
            transport=transport,
        )


def retry(
    func: Callable[[], T],
    *,
    retries: int,
    backoff_factor: float,
    max_retry_after: float = _DEFAULT_MAX_RETRY_AFTER,
    sleep: Callable[[float], None] | None = None,
) -> T:
    """
    Calls `func` and returns its result, calling it again up to `retries` times if it raises
    `httpx2.TransportError` or `httpx2.HTTPStatusError` with a status in `RETRY_STATUS_CODES`.
    `func` is expected to call `raise_for_status()`. Re-raises the last error when out of retries.

    Waits as urllib3's `Retry` does: the response's `Retry-After` delay if it is positive,
    otherwise nothing before the first retry and `backoff_factor * 2 ** (n - 1)` seconds (up to
    two minutes) before the n-th consecutive retry after that. Re-raises instead of waiting if
    `Retry-After` exceeds `max_retry_after`, e.g. when the caller cannot wait that long.
    `sleep` defaults to `time.sleep`.

    Wrap only what is safe to repeat.
    """
    attempt = 0
    while True:
        try:
            return func()
        except (httpx2.TransportError, httpx2.HTTPStatusError) as e:
            if attempt >= retries or not _is_retryable(e):
                raise
            retry_after = _get_retry_after(e)
            if retry_after is not None and retry_after > max_retry_after:
                raise
            attempt += 1
            delay = retry_after or _get_backoff(attempt, backoff_factor)
            logger.warning("Retrying in %.1fs (%d/%d) after %r", delay, attempt, retries, e)
            (sleep or time.sleep)(delay)


def _get_headers(headers: Mapping[str, str] | None) -> httpx2.Headers:
    result = httpx2.Headers({"User-Agent": USER_AGENT})
    if headers is not None:
        result.update(headers)  # case-insensitive, so a caller's user-agent replaces ours
    return result


def _get_verify(
    verify: ssl.SSLContext | bool,
    transport: httpx2.BaseTransport | None,
) -> ssl.SSLContext | bool:
    # httpx2 ignores `verify` when given a transport, so don't build a context for nothing.
    if verify is True and transport is None:
        return get_default_ssl_context()
    return verify


def _is_retryable(error: httpx2.TransportError | httpx2.HTTPStatusError) -> bool:
    if isinstance(error, httpx2.HTTPStatusError):
        return error.response.status_code in RETRY_STATUS_CODES
    return True


def _get_retry_after(error: httpx2.TransportError | httpx2.HTTPStatusError) -> float | None:
    if not isinstance(error, httpx2.HTTPStatusError):
        return None
    value = error.response.headers.get("Retry-After")
    if value is None:
        return None
    value = value.strip()
    if value.isdigit():
        seconds = float(value)
    else:
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        seconds = (retry_at - datetime.now(UTC)).total_seconds()
    return max(seconds, 0.0)


def _get_backoff(attempt: int, backoff_factor: float) -> float:
    if attempt <= 1:
        return 0
    return min(_MAX_BACKOFF, backoff_factor * 2 ** (attempt - 1))
