import csv
import sys
from dataclasses import replace

import httpx2
import pytest

from gpuhunt import AcceleratorVendor, CatalogItem
from gpuhunt.__main__ import main
from gpuhunt.providers.cloudrift import CloudRiftProvider
from tests.http_mock import HTTPMock

URL = "https://api.cloudrift.ai/public/gpu-offers.json"
VARIANT = {
    "name": "rtx59-7-48-750-xam.2",
    "gpu_count": 2,
    "price_per_hour": 1.38,
    "vcpu": 14,
    "ram_gb": 96,
    "disk_gb": 1400,
    "vram_gb": 31.8427734375,
    "supports_vm": True,
    "launchable_now": False,
}


@pytest.fixture(autouse=True)
def clear_server_override(monkeypatch):
    monkeypatch.delenv("CLOUDRIFT_SERVER_ADDRESS", raising=False)


def test_collect_without_api_key(http_mock: HTTPMock, monkeypatch, tmp_path):
    monkeypatch.delenv("CLOUDRIFT_API_KEY", raising=False)
    output = tmp_path / "cloudrift.csv"
    monkeypatch.setattr(sys, "argv", ["gpuhunt", "cloudrift", "--output", str(output)])
    offer = {"gpu_model": "NVIDIA RTX 5090", "datacenter": "site", "variants": [VARIANT]}
    http_mock.get(URL, json={"offers": [offer]})

    main()

    with output.open() as f:
        (row,) = csv.DictReader(f)
    assert (row["instance_name"], row["location"]) == (VARIANT["name"], "site")


def test_vm_variants_per_datacenter(http_mock: HTTPMock, monkeypatch):
    monkeypatch.setenv("CLOUDRIFT_API_KEY", "unused")
    offer = {
        "gpu_model": "NVIDIA RTX 5090",
        "datacenter": "site_a",
        "price_per_gpu_hour": 0.50,
        "vram_gb": 32,
        "launchable_now": False,
        "variants": [
            VARIANT,
            dict(VARIANT, name="rtx59-large.2", price_per_hour=1.50, ram_gb=128),
        ],
    }
    other_site = dict(
        offer,
        datacenter="site-b",
        launchable_now=True,
        variants=[
            dict(VARIANT, launchable_now=True, price_per_hour=1.20),
            dict(VARIANT, name="rtx59-container.2", launchable_now=True, supports_vm=False),
        ],
    )
    http_mock.get(URL, json={"offers": [offer, other_site]})

    items = CloudRiftProvider().get()

    (request,) = http_mock.request_history
    assert not request.content and not request.qs
    assert "X-API-Key" not in request.headers and "Authorization" not in request.headers
    assert set(request.timeout.values()) == {15}
    busy = CatalogItem(
        provider="cloudrift",
        instance_name="rtx59-7-48-750-xam.2",
        location="site_a",
        price=1.38,
        cpu=14,
        memory=96,
        disk_size=1400,
        gpu_count=2,
        gpu_vendor=AcceleratorVendor.NVIDIA,
        gpu_name="RTX5090",
        gpu_memory=31.8427734375,
        spot=False,
    )
    assert items == [
        replace(busy, location="site-b", price=1.20),
        busy,
        replace(busy, instance_name="rtx59-large.2", price=1.50, memory=128),
    ]


@pytest.mark.parametrize(
    "model, name, vendor",
    [
        ("AMD MI350X", "MI350X", AcceleratorVendor.AMD),
        ("NVIDIA A100 SXM4 40GB", "A100", AcceleratorVendor.NVIDIA),
        ("NVIDIA H200 NVL", "H200NVL", AcceleratorVendor.NVIDIA),
        ("NVIDIA L40S 48GB", "L40S", AcceleratorVendor.NVIDIA),
        ("RTX 4090", "RTX4090", AcceleratorVendor.NVIDIA),
        ("NVIDIA RTX PRO 6000", "RTXPRO6000", AcceleratorVendor.NVIDIA),
        ("NVIDIA V100 SXM2", "V100", AcceleratorVendor.NVIDIA),
        ("NVIDIA V100 SXM3", "V100", AcceleratorVendor.NVIDIA),
    ],
)
def test_gpu_models(http_mock: HTTPMock, model, name, vendor):
    offer = {"gpu_model": model, "datacenter": "site", "variants": [VARIANT]}
    http_mock.get(URL, json={"offers": [offer]})
    (item,) = CloudRiftProvider().get()
    assert (item.gpu_name, item.gpu_vendor) == (name, vendor)


def test_unknown_model_logged_and_skipped(http_mock: HTTPMock, caplog):
    offer = {"gpu_model": "NVIDIA A1000", "datacenter": "site", "variants": [VARIANT]}
    http_mock.get(URL, json={"offers": [offer]})
    assert CloudRiftProvider().get() == []
    assert "NVIDIA A1000" in caplog.text


def test_server_override_and_retry_after(http_mock: HTTPMock, monkeypatch, mocker):
    monkeypatch.setenv("CLOUDRIFT_SERVER_ADDRESS", "https://example.com/")
    sleep = mocker.patch("gpuhunt._internal.http.time.sleep")
    http_mock.get(
        "https://example.com/public/gpu-offers.json",
        [
            {"status_code": 429, "headers": {"Retry-After": "300"}},
            {"json": {"offers": []}},
        ],
    )
    assert CloudRiftProvider().get() == []
    sleep.assert_called_once_with(300)
    assert http_mock.call_count == 2


def test_http_error(http_mock: HTTPMock):
    http_mock.get(URL, status_code=403)
    with pytest.raises(httpx2.HTTPStatusError):
        CloudRiftProvider().get()
    assert http_mock.call_count == 1


@pytest.mark.parametrize("data", ["error", {"data": {}}, {"offers": {}}])
def test_invalid_feed(http_mock: HTTPMock, data):
    http_mock.get(URL, json=data)
    with pytest.raises(ValueError, match="CloudRift"):
        CloudRiftProvider().get()
