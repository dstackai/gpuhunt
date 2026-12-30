import pytest
import requests

from gpuhunt import AcceleratorVendor, CatalogItem
from gpuhunt.providers.nocthost import OFFERS_URL, NoctHostProvider


class TestGet:
    def test_available_offers_sorted_by_price(self, requests_mock) -> None:
        requests_mock.get(
            OFFERS_URL,
            json={
                "offers": [
                    {
                        "id": "g2-gpu-rtx4000a2-s",
                        "cloud": "Linode",
                        "gpu_model": "RTX4000 ADA",
                        "gpu_count": 2,
                        "fractional": False,
                        "vram_gb_per_gpu": 20,
                        "vram_gb_total": 40,
                        "vcpu": 8,
                        "ram_gb": 32,
                        "disk_gb": 640,
                        "regions": [
                            {"id": "fra", "city": "Frankfurt", "price_per_hour_usd": 1.15},
                            {"id": "ord", "city": "Chicago", "price_per_hour_usd": 1.05},
                        ],
                    },
                    {
                        "id": "l4-90",
                        "cloud": "OVHcloud",
                        "gpu_model": "L4",
                        "gpu_count": 1,
                        "fractional": False,
                        "vram_gb_per_gpu": 24,
                        "vram_gb_total": 24,
                        "vcpu": 15,
                        "ram_gb": 90,
                        "disk_gb": 300,
                        "regions": [
                            {"id": "cdg", "city": "Paris", "price_per_hour_usd": 0.99},
                        ],
                    },
                ]
            },
        )

        offers = NoctHostProvider().get()

        assert offers == [
            CatalogItem(
                provider="nocthost",
                instance_name="l4-90",
                location="cdg",
                price=0.99,
                cpu=15,
                memory=90.0,
                disk_size=300.0,
                gpu_count=1,
                gpu_vendor=AcceleratorVendor.NVIDIA,
                gpu_name="L4",
                gpu_memory=24.0,
                spot=False,
                provider_data={"cloud": "OVHcloud", "city": "Paris"},
            ),
            CatalogItem(
                provider="nocthost",
                instance_name="g2-gpu-rtx4000a2-s",
                location="ord",
                price=1.05,
                cpu=8,
                memory=32.0,
                disk_size=640.0,
                gpu_count=2,
                gpu_vendor=AcceleratorVendor.NVIDIA,
                gpu_name="RTX4000Ada",
                gpu_memory=20.0,
                spot=False,
                provider_data={"cloud": "Linode", "city": "Chicago"},
            ),
            CatalogItem(
                provider="nocthost",
                instance_name="g2-gpu-rtx4000a2-s",
                location="fra",
                price=1.15,
                cpu=8,
                memory=32.0,
                disk_size=640.0,
                gpu_count=2,
                gpu_vendor=AcceleratorVendor.NVIDIA,
                gpu_name="RTX4000Ada",
                gpu_memory=20.0,
                spot=False,
                provider_data={"cloud": "Linode", "city": "Frankfurt"},
            ),
        ]

    def test_derives_gpu_count_and_skips_fractional_or_unknown(self, requests_mock) -> None:
        requests_mock.get(
            OFFERS_URL,
            json={
                "offers": [
                    {
                        "id": "vcg-a40-96c-480g-192vram",
                        "cloud": "Vultr",
                        "gpu_model": "A40",
                        "gpu_count": None,
                        "fractional": False,
                        "vram_gb_per_gpu": None,
                        "vram_gb_total": 192,
                        "vcpu": 96,
                        "ram_gb": 480,
                        "disk_gb": 1400,
                        "regions": [
                            {"id": "lhr", "city": "London", "price_per_hour_usd": 9.589},
                            {"id": "free", "city": "Zero", "price_per_hour_usd": 0},
                        ],
                    },
                    {
                        "id": "vcg-a16-slice",
                        "cloud": "Vultr",
                        "gpu_model": "A16",
                        "gpu_count": 1,
                        "fractional": True,
                        "vram_gb_per_gpu": 8,
                        "vram_gb_total": 8,
                        "vcpu": 3,
                        "ram_gb": 32,
                        "disk_gb": 170,
                        "regions": [
                            {"id": "ewr", "city": "New Jersey", "price_per_hour_usd": 0.33}
                        ],
                    },
                    {
                        "id": "future-gpu",
                        "cloud": "OVHcloud",
                        "gpu_model": "UNKNOWN_GPU",
                        "gpu_count": 1,
                        "fractional": False,
                        "vram_gb_per_gpu": 64,
                        "vram_gb_total": 64,
                        "vcpu": 16,
                        "ram_gb": 64,
                        "disk_gb": 200,
                        "regions": [{"id": "fra", "city": "Frankfurt", "price_per_hour_usd": 2.5}],
                    },
                ]
            },
        )

        offers = NoctHostProvider().get()

        assert len(offers) == 1
        assert offers[0].instance_name == "vcg-a40-96c-480g-192vram"
        assert offers[0].gpu_count == 4
        assert offers[0].gpu_memory == 48.0
        assert offers[0].gpu_name == "A40"

    def test_http_and_payload_errors_propagate(self, requests_mock) -> None:
        requests_mock.get(OFFERS_URL, status_code=503)
        with pytest.raises(requests.HTTPError):
            NoctHostProvider().get()

        requests_mock.get(OFFERS_URL, json={"unexpected": True})
        with pytest.raises(ValueError, match="Unexpected response"):
            NoctHostProvider().get()
