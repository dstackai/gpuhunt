import logging
from typing import TypedDict, cast

import requests

from gpuhunt._internal.models import AcceleratorVendor, CatalogItem, JSONObject, QueryFilter
from gpuhunt.providers.base import OnlineProvider

logger = logging.getLogger(__name__)

OFFERS_URL = "https://api.nocthost.com/public/v1/gpus"
TIMEOUT = 30

# gpu_model in the NoctHost API -> (gpuhunt GPU name, vendor, VRAM per GPU in GB).
# Default per-GPU VRAM is used when an upstream catalog entry omits gpu_count / vram_gb_per_gpu.
_GPUS: dict[str, tuple[str, AcceleratorVendor, int]] = {
    "A10": ("A10", AcceleratorVendor.NVIDIA, 24),
    "A16": ("A16", AcceleratorVendor.NVIDIA, 16),
    "A40": ("A40", AcceleratorVendor.NVIDIA, 48),
    "A100": ("A100", AcceleratorVendor.NVIDIA, 80),
    "H100": ("H100", AcceleratorVendor.NVIDIA, 80),
    "L4": ("L4", AcceleratorVendor.NVIDIA, 24),
    "L40S": ("L40S", AcceleratorVendor.NVIDIA, 48),
    "RTX4000 ADA": ("RTX4000Ada", AcceleratorVendor.NVIDIA, 20),
}


class NoctHostCatalogItemProviderData(TypedDict):
    cloud: str
    city: str


class NoctHostProvider(OnlineProvider):
    """Online provider for NoctHost (https://nocthost.com) hourly GPU servers.

    Reads the public, unauthenticated GPU offers feed at https://api.nocthost.com/public/v1/gpus.
    """

    NAME = "nocthost"

    def __init__(self, url: str = OFFERS_URL):
        self.url = url

    @classmethod
    def from_env(cls) -> "NoctHostProvider":
        return cls()

    def get(
        self,
        query_filter: QueryFilter | None = None,
        balance_resources: bool = True,
        apply_filter: bool = False,
    ) -> list[CatalogItem]:
        response = requests.get(self.url, timeout=TIMEOUT)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict) or not isinstance(data.get("offers"), list):
            raise ValueError("Unexpected response from NoctHost public GPU catalog")

        offers: list[CatalogItem] = []
        for offer in data["offers"]:
            if not isinstance(offer, dict):
                logger.warning("Skipping malformed NoctHost offer: %r", offer)
                continue
            offers.extend(_make_items(offer))
        return sorted(offers, key=lambda item: item.price)


def _make_items(offer: dict) -> list[CatalogItem]:
    offer_id = offer.get("id")
    if not offer_id:
        logger.warning("Skipping NoctHost offer without id: %r", offer)
        return []
    if offer.get("fractional"):
        logger.debug("Skipping fractional NoctHost offer %s", offer_id)
        return []

    known = _GPUS.get(str(offer.get("gpu_model", "")))
    if known is None:
        logger.warning(
            "Skipping NoctHost offer %s with unknown gpu_model %r",
            offer_id,
            offer.get("gpu_model"),
        )
        return []

    gpu_name, vendor, default_vram = known
    try:
        vcpu = int(offer["vcpu"])
        ram_gb = float(offer["ram_gb"])
        disk_gb = float(offer["disk_gb"])
        total_vram = float(offer["vram_gb_total"])
        raw_per_gpu = offer.get("vram_gb_per_gpu")
        per_gpu = float(raw_per_gpu) if raw_per_gpu else float(default_vram)
        raw_count = offer.get("gpu_count")
        count = int(raw_count) if raw_count else max(1, round(total_vram / per_gpu))
        cloud = str(offer["cloud"])
        regions = offer["regions"]
        if not isinstance(regions, list):
            raise TypeError("regions must be a list")
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        logger.warning("Skipping malformed NoctHost offer %s: %s", offer_id, exc)
        return []

    if vcpu <= 0 or ram_gb <= 0 or disk_gb <= 0 or count <= 0 or per_gpu <= 0:
        logger.warning("Skipping NoctHost offer %s with non-positive resources", offer_id)
        return []

    items: list[CatalogItem] = []
    for region in regions:
        if not isinstance(region, dict):
            continue
        location = region.get("id")
        raw_price = region.get("price_per_hour_usd")
        if not location or raw_price is None or isinstance(raw_price, bool):
            continue
        try:
            price = float(raw_price)
        except (TypeError, ValueError):
            continue
        if price <= 0:
            continue
        provider_data = NoctHostCatalogItemProviderData(
            cloud=cloud,
            city=str(region.get("city", "")),
        )
        items.append(
            CatalogItem(
                provider=NoctHostProvider.NAME,
                instance_name=str(offer_id),
                location=str(location),
                price=price,
                cpu=vcpu,
                memory=ram_gb,
                gpu_count=count,
                gpu_name=gpu_name,
                gpu_memory=per_gpu,
                gpu_vendor=vendor,
                spot=False,
                disk_size=disk_gb,
                provider_data=cast(JSONObject, dict(provider_data)),
            )
        )
    return items
