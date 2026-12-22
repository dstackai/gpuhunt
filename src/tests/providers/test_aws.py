from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx2
import pytest

from gpuhunt._internal.models import AcceleratorVendor
from gpuhunt.providers.aws import (
    EC2_PRICING_URL,
    PRICING_DOWNLOAD_RETRIES,
    PRICING_FILTERS,
    AWSProvider,
    _get_gpu_memory_gib,
    _make_offer,
    _PricingRow,
)
from tests.http_mock import HTTPMock


def pricing_row(**kwargs) -> _PricingRow:
    defaults: dict[str, Any] = dict(
        instance_name="g5.xlarge",
        location="us-east-1",
        price=1.006,
        cpu=4,
        memory=16.0,
        gpu_count=1,
    )
    return _PricingRow(**{**defaults, **kwargs})


class TestSkip:
    def test_skips_trainium(self):
        row = {
            **{key: values[0] for key, values in PRICING_FILTERS.items()},
            "Instance Type": "trn3.3xlarge",
            "Instance Family": "Machine Learning ASIC Instances",
            "GPU": "1",
        }
        assert AWSProvider()._skip(row)


class TestMakeOffer:
    def test_gpu_instance(self):
        offer = _make_offer(pricing_row(), gpus={"g5.xlarge": ("A10G", 24.0)})
        assert offer.gpu_count == 1
        assert offer.gpu_vendor == AcceleratorVendor.NVIDIA
        assert offer.gpu_name == "A10G"
        assert offer.gpu_memory == 24.0

    def test_gpu_instance_without_gpu_details_becomes_cpu_instance(self):
        offer = _make_offer(pricing_row(), gpus={})
        assert offer.gpu_count == 0
        assert offer.gpu_vendor is None
        assert offer.gpu_name is None
        assert offer.gpu_memory is None

    def test_cpu_instance(self):
        offer = _make_offer(
            pricing_row(instance_name="c5.large", gpu_count=0),
            gpus={"g5.xlarge": ("A10G", 24.0)},
        )
        assert offer.gpu_count == 0
        assert offer.gpu_vendor is None
        assert offer.gpu_name is None


class TestGetGpuMemoryGib:
    @pytest.mark.parametrize(
        ("name", "memory_mib", "expected"),
        [
            ("B300", 275040, 270),
            ("L4", 22888, 24),
            ("RTX PRO Server 6000", 98304, 96),
        ],
    )
    def test_full_gpu_configuration(self, name, memory_mib, expected):
        assert _get_gpu_memory_gib(name, memory_mib) == expected


class TestDownloadPricingFile:
    def test_restarts_interrupted_download(self, http_mock: HTTPMock, tmp_path: Path):
        http_mock.get(
            EC2_PRICING_URL,
            response_list=[{"stream": _InterruptedStream(b"partial")}, {"content": b"complete"}],
        )
        cache_path = tmp_path / "index.csv"
        AWSProvider(cache_path=str(cache_path))._download_pricing_file()
        assert cache_path.read_bytes() == b"complete"
        assert list(tmp_path.iterdir()) == [cache_path]

    def test_fails_after_all_attempts(self, http_mock: HTTPMock, tmp_path: Path):
        http_mock.get(EC2_PRICING_URL, status_code=404)
        with pytest.raises(RuntimeError, match="Failed to download AWS pricing file"):
            AWSProvider(cache_path=str(tmp_path / "index.csv"))._download_pricing_file()
        assert http_mock.call_count == PRICING_DOWNLOAD_RETRIES
        assert list(tmp_path.iterdir()) == []


class _InterruptedStream(httpx2.SyncByteStream):
    def __init__(self, data: bytes) -> None:
        self._data = data

    def __iter__(self) -> Iterator[bytes]:
        yield self._data
        raise httpx2.ReadError("Connection reset")
