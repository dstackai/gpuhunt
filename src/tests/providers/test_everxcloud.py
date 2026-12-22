import pytest

from gpuhunt._internal.errors import MissingCredsError
from gpuhunt._internal.models import AcceleratorVendor
from gpuhunt.providers.everxcloud import API_URL, EverXCloudProvider, get_dstack_gpu_name

OFFERS_URL = f"{API_URL}/v1/offers"


def make_offer(**overrides) -> dict:
    offer = {
        "id": "a88e0533-9b22-4124-b927-3afaecd73b2c",
        "gpu_model": "rtx-pro-6000-96gb-mig-1g-24gb",
        "gpu_count": 1,
        "kind": "gpu",
        "gpu_access": "mig",
        "vram_gb": 24,
        "vcpu": 7,
        "ram_gb": 14,
        "disk_gb": 203,
        "region": "sg",
        "interruptible": False,
        "hourly_price_micro": 450000,
        "availability": "available",
        "orderable": True,
    }
    offer.update(overrides)
    return offer


def page(offers: list[dict], next_cursor: str | None = None) -> dict:
    return {"success": True, "data": offers, "meta": {"limit": 100, "next_cursor": next_cursor}}


class TestGet:
    def test_maps_offer_to_catalog_item(self, requests_mock):
        requests_mock.get(OFFERS_URL, json=page([make_offer()]))

        [item] = EverXCloudProvider(api_key="k").get()

        assert item.provider == "everxcloud"
        assert item.instance_name == "a88e0533-9b22-4124-b927-3afaecd73b2c"
        assert item.location == "sg"
        assert item.price == 0.45
        assert (item.cpu, item.memory, item.disk_size) == (7, 14, 203)
        assert item.gpu_vendor == AcceleratorVendor.NVIDIA
        assert (item.gpu_count, item.gpu_name, item.gpu_memory) == (1, "RTXPRO6000", 24)
        assert item.spot is False
        assert item.provider_data["price_micro"] == 450000

    def test_sends_bearer_token_and_user_agent(self, requests_mock):
        requests_mock.get(OFFERS_URL, json=page([]))

        EverXCloudProvider(api_key="secret").get()

        headers = requests_mock.last_request.headers
        assert headers["Authorization"] == "Bearer secret"
        assert headers["User-Agent"].startswith("gpuhunt/")

    def test_follows_pagination_cursor(self, requests_mock):
        requests_mock.get(
            OFFERS_URL,
            [
                {"json": page([make_offer(id="a")], next_cursor="c1")},
                {"json": page([make_offer(id="b", hourly_price_micro=300000)])},
            ],
        )

        items = EverXCloudProvider(api_key="k").get()

        assert requests_mock.request_history[1].qs["cursor"] == ["c1"]
        assert [i.instance_name for i in items] == ["b", "a"]  # sorted by price

    def test_interruptible_offer_is_spot(self, requests_mock):
        requests_mock.get(OFFERS_URL, json=page([make_offer(interruptible=True)]))

        [item] = EverXCloudProvider(api_key="k").get()

        assert item.spot is True

    @pytest.mark.parametrize(
        "overrides",
        [
            {"kind": "cpu", "gpu_count": 0},
            {"availability": "sold_out"},
            {"orderable": False},
            {"gpu_model": "unknown-gpu-1gb"},
        ],
    )
    def test_skips_unusable_offers(self, requests_mock, overrides):
        requests_mock.get(OFFERS_URL, json=page([make_offer(**overrides)]))

        assert EverXCloudProvider(api_key="k").get() == []


class TestGpuName:
    @pytest.mark.parametrize(
        ["gpu_model", "expected"],
        [
            ("b300-288gb", "B300"),
            ("b300-288gb-mig-2g-67gb", "B300"),
            ("rtx-4090-24gb-shared-11gb-locked", "RTX4090"),
            ("rtx-5090-32gb", "RTX5090"),
            ("rtx-pro-6000-96gb", "RTXPRO6000"),
            ("h100-80gb", "H100"),
            ("mystery", None),
        ],
    )
    def test_get_dstack_gpu_name(self, gpu_model, expected):
        assert get_dstack_gpu_name(gpu_model) == expected


class TestFromEnv:
    def test_requires_api_key(self, monkeypatch):
        monkeypatch.delenv("EVERXCLOUD_API_KEY", raising=False)
        with pytest.raises(MissingCredsError):
            EverXCloudProvider.from_env()

    def test_reads_api_key(self, monkeypatch):
        monkeypatch.setenv("EVERXCLOUD_API_KEY", "abc")
        assert EverXCloudProvider.from_env().api_key == "abc"
