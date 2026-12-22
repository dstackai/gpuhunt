import logging
import os
from typing import NotRequired, cast

import httpx2
from typing_extensions import TypedDict

from gpuhunt._internal.http import HTTPClient
from gpuhunt._internal.models import AcceleratorVendor, CatalogItem, JSONObject, QueryFilter
from gpuhunt.providers.base import OnlineProvider, get_creds_env

logger = logging.getLogger(__name__)

API_URL = "https://backendn.jarvislabs.net"
SERVER_META_PATH = "/misc/server_meta"
TIMEOUT = 30
# JarvisLabs exposes offer regions in server_meta, but VM provisioning calls must be sent
# to region-specific API hosts and server_meta does not include those hosts. Keep this
# allowlist in sync with the known provisioning hosts and do not advertise offers for
# unknown regions, otherwise dstack may select capacity it cannot create.
JARVISLABS_REGION_URLS = {
    "india-01": "https://backendprod.jarvislabs.net",
    "india-chennai-01": "https://backendc.jarvislabs.net",
    "india-noida-01": "https://backendn.jarvislabs.net",
    "europe-01": "https://backendeu.jarvislabs.net",
}
# Explicit mappings for human-reviewed JarvisLabs GPU tokens that differ from
# gpuhunt canonical GPU names. Keep unmapped spaced names out of the catalog so
# new provider tokens do not get normalized incorrectly and silently.
JARVISLABS_GPU_NAME_OVERRIDES = {
    "A100-80GB": ("A100", 80.0),
    "RTX-PRO6000": ("RTXPRO6000", 96.0),
    "RTX PRO 6000": ("RTXPRO6000", 96.0),
}


class JarvisLabsCatalogItemProviderData(TypedDict):
    # Original JarvisLabs API GPU type, set only when gpuhunt normalization loses
    # the create-time token, e.g. A100-80GB -> A100 or RTX-PRO6000 -> RTXPRO6000.
    # dstack uses this value for VM creation.
    gpu_type: NotRequired[str]


class JarvisLabsProvider(OnlineProvider):
    NAME = "jarvislabs"

    def __init__(self, api_key: str, api_url: str = API_URL):
        self.api_key = api_key
        self.api_url = api_url.rstrip("/")

    @classmethod
    def from_env(cls) -> "JarvisLabsProvider":
        return cls(
            api_key=get_creds_env("JL_API_KEY"),
            api_url=os.getenv("JARVISLABS_API_URL", API_URL),
        )

    def get(
        self,
        query_filter: QueryFilter | None = None,
        balance_resources: bool = True,
        apply_filter: bool = False,
    ) -> list[CatalogItem]:
        offers = self.fetch_offers(query_filter=query_filter)
        return sorted(offers, key=lambda i: i.price)

    def fetch_offers(self, query_filter: QueryFilter | None = None) -> list[CatalogItem]:
        response = self._make_request("GET", SERVER_META_PATH)
        return _make_offers(response.json())

    def _make_request(self, method: str, path: str) -> httpx2.Response:
        with HTTPClient(timeout=TIMEOUT, follow_redirects=True) as client:
            response = client.request(
                method,
                f"{self.api_url}{path}",
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
        response.raise_for_status()
        return response


def _make_offers(data: dict) -> list[CatalogItem]:
    offers: list[CatalogItem] = []
    for gpu in data.get("server_meta") or []:
        offers.extend(_make_gpu_offers(gpu))
    offers.extend(_make_cpu_offers(data.get("cpu_meta") or {}))
    return offers


def _make_gpu_offers(gpu: dict) -> list[CatalogItem]:
    region = gpu.get("region")
    if not region:
        return []
    workload_type = gpu.get("workload_type")
    # JarvisLabs returns `None` for older VM-capable rows, e.g. EU H100/H200.
    # Confirmed by provisioning an H100 VM from a `None` row.
    if workload_type not in ("vm", None):
        return []
    if region not in JARVISLABS_REGION_URLS:
        logger.warning(
            "Skipping JarvisLabs GPU VM offer in unsupported region %s; "
            "JarvisLabs does not expose provisioning endpoint discovery",
            region,
        )
        return []

    gpu_type = gpu.get("gpu_type")
    if not gpu_type:
        logger.warning("Skipping JarvisLabs GPU offer without gpu_type: %s", gpu)
        return []

    price = _as_float(gpu.get("price_per_hour"))
    if price is None:
        logger.warning("Skipping JarvisLabs GPU offer without price: %s", gpu_type)
        return []

    gpu_spec = _gpu_name_and_memory(gpu_type, gpu.get("vram"))
    if gpu_spec is None:
        logger.warning("Skipping JarvisLabs GPU offer with unmapped gpu_type: %s", gpu_type)
        return []
    gpu_name, gpu_memory = gpu_spec
    if gpu_memory is None:
        logger.warning("Skipping JarvisLabs GPU offer with unknown VRAM: %s", gpu_type)
        return []

    cpu_per_gpu = _as_int(gpu.get("cpus_per_gpu"))
    ram_per_gpu = _as_float(gpu.get("ram_per_gpu"))
    if cpu_per_gpu is None or ram_per_gpu is None:
        logger.warning("Skipping JarvisLabs GPU offer without CPU/RAM: %s", gpu_type)
        return []

    offers = _make_gpu_offers_for_price(
        region=region,
        gpu_name=gpu_name,
        gpu_memory=gpu_memory,
        price=price,
        cpu_per_gpu=cpu_per_gpu,
        ram_per_gpu=ram_per_gpu,
        available_devices=_available_devices(gpu),
        max_gpus_per_instance=_max_gpus_per_instance(gpu),
        provider_data=_gpu_provider_data(gpu_type, gpu_name),
        spot=False,
    )

    # JarvisLabs supports spot for containers/templates, not VMs. This provider
    # only publishes VM-capable offers because dstack provisions JarvisLabs VMs.
    return offers


def _make_gpu_offers_for_price(
    *,
    region: str,
    gpu_name: str,
    gpu_memory: float,
    price: float,
    cpu_per_gpu: int,
    ram_per_gpu: float,
    available_devices: int,
    max_gpus_per_instance: int,
    provider_data: JSONObject,
    spot: bool,
) -> list[CatalogItem]:
    offers: list[CatalogItem] = []
    for gpu_count in _supported_gpu_counts(
        available_devices=available_devices,
        max_gpus_per_instance=max_gpus_per_instance,
    ):
        offers.append(
            CatalogItem(
                provider=JarvisLabsProvider.NAME,
                instance_name=_gpu_instance_name(gpu_name, gpu_count),
                location=region,
                price=round(price * gpu_count, 5),
                cpu=cpu_per_gpu * gpu_count,
                memory=ram_per_gpu * gpu_count,
                gpu_vendor=AcceleratorVendor.NVIDIA,
                gpu_count=gpu_count,
                gpu_name=gpu_name,
                gpu_memory=gpu_memory,
                spot=spot,
                disk_size=None,
                provider_data=provider_data,
            )
        )
    return offers


def _make_cpu_offers(cpu_meta: dict) -> list[CatalogItem]:
    offers: list[CatalogItem] = []
    # The JarvisLabs SDK resolves CPU VMs from cpu_meta.combinations and creates them via
    # templates/vm/cpu/create; cpu_meta.workload_type is not the GPU workload selector.
    for combo in cpu_meta.get("combinations") or []:
        if not combo.get("available"):
            continue
        vcpus = _as_int(combo.get("vcpus"))
        ram_gb = _as_float(combo.get("ram_gb"))
        price = _as_float(combo.get("price"))
        if vcpus is None or ram_gb is None or price is None:
            logger.warning("Skipping JarvisLabs CPU offer with incomplete specs: %s", combo)
            continue
        for region, available in (combo.get("regions") or {}).items():
            if not available:
                continue
            if region not in JARVISLABS_REGION_URLS:
                logger.warning(
                    "Skipping JarvisLabs CPU VM offer in unsupported region %s; "
                    "JarvisLabs does not expose provisioning endpoint discovery",
                    region,
                )
                continue
            offers.append(
                CatalogItem(
                    provider=JarvisLabsProvider.NAME,
                    instance_name=f"cpu-{vcpus}x{int(ram_gb)}",
                    location=region,
                    price=price,
                    cpu=vcpus,
                    memory=ram_gb,
                    gpu_vendor=None,
                    gpu_count=0,
                    gpu_name=None,
                    gpu_memory=None,
                    spot=False,
                    disk_size=None,
                )
            )
    return offers


def _gpu_provider_data(gpu_type: str, gpu_name: str) -> JSONObject:
    if gpu_type == gpu_name:
        return {}
    return cast(JSONObject, JarvisLabsCatalogItemProviderData(gpu_type=gpu_type))


def _supported_gpu_counts(*, available_devices: int, max_gpus_per_instance: int) -> list[int]:
    if available_devices <= 0 or max_gpus_per_instance <= 0:
        return []
    return list(range(1, min(available_devices, max_gpus_per_instance) + 1))


def _available_devices(gpu: dict) -> int:
    return (
        _as_int(gpu.get("effective_num_free_devices")) or _as_int(gpu.get("num_free_devices")) or 0
    )


def _max_gpus_per_instance(gpu: dict) -> int:
    return _as_int(gpu.get("num_gpus")) or 1


def _gpu_name_and_memory(gpu_type: str, vram: object) -> tuple[str, float | None] | None:
    gpu_name, default_memory = JARVISLABS_GPU_NAME_OVERRIDES.get(gpu_type, (gpu_type, None))
    if gpu_name == gpu_type and any(c.isspace() for c in gpu_type):
        return None
    return gpu_name, _as_float(vram) or default_memory


def _gpu_instance_name(gpu_name: str, gpu_count: int) -> str:
    return f"{gpu_name}-{gpu_count}x"


def _as_int(value: object) -> int | None:
    if not isinstance(value, str | int | float) or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _as_float(value: object) -> float | None:
    if not isinstance(value, str | int | float) or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None
