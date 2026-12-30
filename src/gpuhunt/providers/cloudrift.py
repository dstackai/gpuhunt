import logging
import os
import re

import httpx2

from gpuhunt import AcceleratorVendor, CatalogItem, QueryFilter, find_accelerators
from gpuhunt._internal.http import HTTPClient, retry
from gpuhunt.providers.base import OfflineProvider

logger = logging.getLogger(__name__)

CLOUDRIFT_SERVER_ADDRESS = "https://api.cloudrift.ai"


class CloudRiftProvider(OfflineProvider):
    NAME = "cloudrift"

    def get(
        self,
        query_filter: QueryFilter | None = None,
        balance_resources: bool = True,
        apply_filter: bool = False,
    ) -> list[CatalogItem]:
        offers = _get_gpu_offers()
        items = [item for offer in offers for item in _make_offers(offer)]
        return sorted(items, key=lambda i: i.price)


def _get_gpu_offers() -> list[dict]:
    server = os.environ.get("CLOUDRIFT_SERVER_ADDRESS", CLOUDRIFT_SERVER_ADDRESS).rstrip("/")
    with HTTPClient(timeout=15, follow_redirects=True) as client:

        def get() -> httpx2.Response:
            return client.get(f"{server}/public/gpu-offers.json").raise_for_status()

        response = retry(get, retries=2, backoff_factor=1)
    data = response.json()
    if not isinstance(data, dict) or not isinstance(data.get("offers"), list):
        raise ValueError("Unexpected CloudRift GPU offers response")
    return data["offers"]


def _make_offers(offer: dict) -> list[CatalogItem]:
    # launchable_now covers all services. dstack checks live VM availability separately.
    variants = [v for v in offer["variants"] if v["supports_vm"]]
    if not variants:
        return []

    model = offer["gpu_model"]
    # Drop manufacturer, form factor and capacity, keeping model suffixes such as NVL.
    name = re.sub(
        r"\b(AMD|Instinct|NVIDIA|GeForce|Tesla|SXM\d*|PCIe|\d+\s*GB)\b",
        "",
        model.replace("-", " "),
        flags=re.IGNORECASE,
    )
    gpus = find_accelerators(
        names=["".join(name.split())], vendors=[AcceleratorVendor.NVIDIA, AcceleratorVendor.AMD]
    )
    if not gpus:
        logger.warning("Unknown CloudRift GPU model %r at %s", model, offer["datacenter"])
        return []

    gpu = gpus[0]
    return [
        CatalogItem(
            provider=CloudRiftProvider.NAME,
            instance_name=variant["name"],
            location=offer["datacenter"],
            spot=False,
            price=variant["price_per_hour"],
            cpu=variant["vcpu"],
            memory=variant["ram_gb"],
            disk_size=variant["disk_gb"],
            gpu_count=variant["gpu_count"],
            gpu_name=gpu.name,
            gpu_memory=variant["vram_gb"],
            gpu_vendor=gpu.vendor,
        )
        for variant in variants
    ]
