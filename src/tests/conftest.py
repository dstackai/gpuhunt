import pytest

from tests.http_mock import HTTPMock


@pytest.fixture
def http_mock(monkeypatch: pytest.MonkeyPatch) -> HTTPMock:
    """Mocks the responses of httpx2 clients. See `HTTPMock`."""
    mock = HTTPMock()
    mock.install(monkeypatch)
    return mock
