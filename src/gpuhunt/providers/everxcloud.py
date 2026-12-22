"""
EverXCloud GPU offers, queried from the public API (https://api.everxcloud.ai).

Every offer is a container on a GPU host: a dedicated GPU, a hardware-isolated MIG slice,
or a time-shared slice. Offers are a live marketplace: offer ids change, so the catalog is
always queried online and must not be cached for long.
"""

import logging
import os
import re

import requests

from gpuhunt._internal.constraints import find_accelerators
from gpuhunt._internal.models import AcceleratorVendor, CatalogItem, QueryFilter
from gpuhunt.providers.base import OnlineProvider, get_creds_env
from gpuhunt.version import __version__

logger = logging.getLogger(__name__)

API_URL = "https://api.everxcloud.ai"
TIMEOUT = 30
PAGE_LIMIT = 100
MAX_PAGES = 20
MICRO = 1_000_000

# `gpu_model` looks like `rtx-pro-6000-96gb`, `b300-288gb-mig-2g-67gb`,
# `rtx-4090-24gb-shared-11gb-locked`. The part before the first `-<n>gb` is the GPU family.
_GPU_FAMILY = re.compile(r"^(?P<family>.+?)-\d+gb(?:-.*)?$")


class EverXCloudProvider(OnlineProvider):
    NAME = "everxcloud"

    def __init__(self, api_key: str, api_url: str = API_URL):
        self.api_key = api_key
        self.api_url = api_url.rstrip("/")

    @classmethod
    def from_env(cls) -> "EverXCloudProvider":
        return cls(
            api_key=get_creds_env("EVERXCLOUD_API_KEY"),
            api_url=os.getenv("EVERXCLOUD_API_URL", API_URL),
        )

    def get(
        self,
        query_filter: QueryFilter | None = None,
        balance_resources: bool = True,
        apply_filter: bool = False,
    ) -> list[CatalogItem]:
        items = []
        for offer in self._list_offers():
            item = _make_item(offer)
            if item is not None:
                items.append(item)
        return sorted(items, key=lambda i: i.price)

    def _list_offers(self) -> list[dict]:
        offers: list[dict] = []
        cursor: str | None = None
        with requests.Session() as session:
            session.headers.update(
                {
                    "Authorization": f"Bearer {self.api_key}",
                    "User-Agent": f"gpuhunt/{__version__}",
                }
            )
            for _ in range(MAX_PAGES):
                params: dict[str, str | int] = {
                    "currency": "USD",
                    "available_now": "true",
                    "limit": PAGE_LIMIT,
                }
                if cursor is not None:
                    params["cursor"] = cursor
                resp = session.get(f"{self.api_url}/v1/offers", params=params, timeout=TIMEOUT)
                resp.raise_for_status()
                body = resp.json()
                offers.extend(body["data"])
                cursor = (body.get("meta") or {}).get("next_cursor")
                if not cursor:
                    break
            else:
                logger.warning("EverXCloud offers truncated after %d pages", MAX_PAGES)
        return offers


def _make_item(offer: dict) -> CatalogItem | None:
    if offer.get("kind", "gpu") != "gpu" or not offer.get("gpu_count"):
        return None
    if offer.get("availability") != "available" or not offer.get("orderable", True):
        return None
    gpu_name = get_dstack_gpu_name(offer["gpu_model"])
    if gpu_name is None:
        logger.warning("Skipping EverXCloud offer with unknown GPU model %s", offer["gpu_model"])
        return None
    return CatalogItem(
        provider=EverXCloudProvider.NAME,
        instance_name=offer["id"],
        location=offer["region"],
        price=offer["hourly_price_micro"] / MICRO,
        cpu=offer["vcpu"],
        memory=float(offer["ram_gb"]),
        disk_size=float(offer["disk_gb"]),
        gpu_vendor=AcceleratorVendor.NVIDIA,
        gpu_count=offer["gpu_count"],
        gpu_name=gpu_name,
        # For MIG and shared offers this is the memory of the slice, not of the whole GPU
        gpu_memory=float(offer["vram_gb"]),
        spot=bool(offer.get("interruptible")),
        provider_data={
            "gpu_model": offer["gpu_model"],
            "gpu_access": offer.get("gpu_access"),
            "price_micro": offer["hourly_price_micro"],
        },
    )


def get_dstack_gpu_name(gpu_model: str) -> str | None:
    """
    >>> get_dstack_gpu_name("rtx-pro-6000-96gb-mig-1g-24gb")
    'RTXPRO6000'
    >>> get_dstack_gpu_name("b300-288gb")
    'B300'
    """
    match = _GPU_FAMILY.match(gpu_model)
    if match is None:
        return None
    name = match["family"].replace("-", "").upper()
    if not find_accelerators(names=[name]):
        return None
    return name
