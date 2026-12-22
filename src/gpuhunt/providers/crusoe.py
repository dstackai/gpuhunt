import base64
import datetime
import hashlib
import hmac
import logging
from collections import defaultdict

import httpx2

from gpuhunt._internal.http import HTTPClient
from gpuhunt._internal.models import (
    AcceleratorVendor,
    CatalogItem,
    CPUArchitecture,
    QueryFilter,
)
from gpuhunt.providers.base import OnlineProvider, get_creds_env

logger = logging.getLogger(__name__)

API_URL = "https://api.crusoecloud.com"
API_VERSION = "/v1alpha5"
SIGNATURE_VERSION = "1.0"
TIMEOUT = 30

GPU_TYPE_MAP: dict[str, tuple[str, AcceleratorVendor, float]] = {
    # gpu_type -> (gpuhunt_name, vendor, vram_gb)
    "A100-PCIe-40GB": ("A100", AcceleratorVendor.NVIDIA, 40),
    "A100-PCIe-80GB": ("A100", AcceleratorVendor.NVIDIA, 80),
    "A100-SXM-80GB": ("A100", AcceleratorVendor.NVIDIA, 80),
    "H100-SXM-80GB": ("H100", AcceleratorVendor.NVIDIA, 80),
    "H200-SXM-141GB": ("H200", AcceleratorVendor.NVIDIA, 141),
    "B200-SXM-180GB": ("B200", AcceleratorVendor.NVIDIA, 180),
    "GB200-NVL-186GB": ("GB200", AcceleratorVendor.NVIDIA, 186),
    "L40S-48GB": ("L40S", AcceleratorVendor.NVIDIA, 48),
    "A40-PCIe-48GB": ("A40", AcceleratorVendor.NVIDIA, 48),
    "MI300X-192GB": ("MI300X", AcceleratorVendor.AMD, 192),
    "MI355X_288GB": ("MI355X", AcceleratorVendor.AMD, 288),
}

# Per-GPU-hour pricing from https://crusoe.ai/cloud/pricing
GPU_PRICING: dict[str, tuple[float, float | None]] = {
    # gpu_type -> (on_demand_per_gpu_hr, spot_per_gpu_hr or None)
    "A100-PCIe-40GB": (1.45, 1.00),
    "A100-PCIe-80GB": (1.65, 1.20),
    "A100-SXM-80GB": (1.95, 1.30),
    "H100-SXM-80GB": (3.90, 1.60),
    "H200-SXM-141GB": (4.29, None),
    # TODO: B200 estimated from B200/H100 ratio on other providers; update once Crusoe publishes rates.
    # GB200 and MI355X pricing not known yet; update once Crusoe publishes rates.
    "B200-SXM-180GB": (7.25, None),
    "L40S-48GB": (1.00, 0.50),
    "A40-PCIe-48GB": (0.90, 0.40),
    "MI300X-192GB": (3.45, 0.95),
}

# Per-vCPU-hour pricing from https://crusoe.ai/cloud/pricing
CPU_PRICING: dict[str, float] = {
    # product_name prefix -> per_vcpu_hr
    "c1a": 0.04,
    "s1a": 0.09,
}


class CrusoeProvider(OnlineProvider):
    NAME = "crusoe"

    def __init__(
        self,
        access_key: str,
        secret_key: str,
        project_id: str,
    ):
        self.access_key = access_key
        self.secret_key = secret_key
        self.project_id = project_id

    @classmethod
    def from_env(cls) -> "CrusoeProvider":
        return cls(
            access_key=get_creds_env("CRUSOE_ACCESS_KEY"),
            secret_key=get_creds_env("CRUSOE_SECRET_KEY"),
            project_id=get_creds_env("CRUSOE_PROJECT_ID"),
        )

    def get(
        self,
        query_filter: QueryFilter | None = None,
        balance_resources: bool = True,
        apply_filter: bool = False,
    ) -> list[CatalogItem]:
        with HTTPClient(timeout=TIMEOUT, follow_redirects=True) as client:
            instance_types = self._get_instance_types(client)
            # Note: capacities reflect hardware availability, not project quotas.
            # Quota enforcement should be done on the dstack side via
            # GET /projects/{project_id}/quotas, which returns per-instance-family
            # quota with max/used/available fields.
            capacities = self._get_capacities(client)
        type_specs = {t["product_name"]: t for t in instance_types}
        available = _get_available_type_locations(capacities)

        offers: list[CatalogItem] = []
        for product_name, locations in available.items():
            spec = type_specs.get(product_name)
            if spec is None:
                logger.warning("Capacity for unknown instance type %s, skipping", product_name)
                continue

            product_offers = _make_offers(product_name, spec, locations)
            offers.extend(product_offers)

        return sorted(offers, key=lambda i: i.price)

    def _get_instance_types(self, client: HTTPClient) -> list[dict]:
        resp = self._request(client, "GET", f"/projects/{self.project_id}/compute/vms/types")
        resp.raise_for_status()
        return resp.json()["items"]

    def _get_capacities(self, client: HTTPClient) -> list[dict]:
        resp = self._request(client, "GET", "/capacities")
        resp.raise_for_status()
        return resp.json()["items"]

    def _request(self, client: HTTPClient, method: str, path: str) -> httpx2.Response:
        dt = str(datetime.datetime.now(datetime.UTC).replace(microsecond=0))
        dt = dt.replace(" ", "T")

        # The signed payload includes the query string, which is empty for these requests.
        payload = f"{API_VERSION}{path}\n\n{method}\n{dt}\n"

        decoded_secret = base64.urlsafe_b64decode(
            self.secret_key + "=" * (-len(self.secret_key) % 4)
        )
        sig = hmac.new(decoded_secret, msg=payload.encode("ascii"), digestmod=hashlib.sha256)
        encoded_sig = base64.urlsafe_b64encode(sig.digest()).decode("ascii").rstrip("=")

        headers = {
            "X-Crusoe-Timestamp": dt,
            "Authorization": f"Bearer {SIGNATURE_VERSION}:{self.access_key}:{encoded_sig}",
        }

        url = f"{API_URL}{API_VERSION}{path}"
        return client.request(method, url, headers=headers)


def _get_cpu_arch(spec: dict) -> CPUArchitecture:
    cpu_type = spec.get("cpu_type", "")
    if cpu_type == "arm64":
        return CPUArchitecture.ARM
    return CPUArchitecture.X86


def _get_available_type_locations(capacities: list[dict]) -> dict[str, list[str]]:
    best_qty: dict[tuple[str, str], int] = defaultdict(int)
    for cap in capacities:
        key = (cap["type"], cap["location"])
        best_qty[key] = max(best_qty[key], cap["quantity"])

    result: dict[str, list[str]] = defaultdict(list)
    for (instance_type, location), qty in best_qty.items():
        if qty > 0:
            result[instance_type].append(location)
    return dict(result)


def _make_offers(product_name: str, spec: dict, locations: list[str]) -> list[CatalogItem]:
    gpu_type = spec.get("gpu_type", "")
    num_gpu = spec.get("num_gpu", 0)

    if num_gpu > 0 and gpu_type:
        return _make_gpu_offers(product_name, spec, gpu_type, locations)
    else:
        return _make_cpu_offers(product_name, spec, locations)


def _make_gpu_offers(
    product_name: str, spec: dict, gpu_type: str, locations: list[str]
) -> list[CatalogItem]:
    gpu_info = GPU_TYPE_MAP.get(gpu_type)
    if gpu_info is None:
        logger.warning("Unknown GPU type %s for %s, skipping", gpu_type, product_name)
        return []

    pricing = GPU_PRICING.get(gpu_type)
    if pricing is None:
        logger.warning("No pricing for GPU type %s (%s), skipping", gpu_type, product_name)
        return []

    gpu_name, gpu_vendor, gpu_memory = gpu_info
    on_demand_per_gpu, spot_per_gpu = pricing
    num_gpu = spec["num_gpu"]
    offers: list[CatalogItem] = []
    for location in locations:
        on_demand_item = CatalogItem(
            provider=CrusoeProvider.NAME,
            instance_name=product_name,
            location=location,
            price=round(num_gpu * on_demand_per_gpu, 2),
            cpu=spec["cpu_cores"],
            memory=float(spec["memory_gb"]),
            gpu_vendor=gpu_vendor,
            gpu_count=num_gpu,
            gpu_name=gpu_name,
            gpu_memory=gpu_memory,
            spot=False,
            disk_size=float(spec["disk_gb"]) if spec.get("disk_gb") else None,
            cpu_arch=_get_cpu_arch(spec),
            # disk_gb: ephemeral NVMe size in GB (0 = no ephemeral disk).
            # Used by dstack to decide whether to create a persistent data disk.
            provider_data={"disk_gb": spec.get("disk_gb", 0)},
        )
        offers.append(on_demand_item)
        # TODO: Enable spot offers once we confirm how to request spot billing
        # via the VM create API (POST /v1alpha5/projects/{pid}/compute/vms/instances).
        # The API schema doesn't have an obvious spot/billing_type field.

    return offers


def _make_cpu_offers(product_name: str, spec: dict, locations: list[str]) -> list[CatalogItem]:
    prefix = product_name.split(".")[0]
    per_vcpu = CPU_PRICING.get(prefix)
    if per_vcpu is None:
        logger.warning("No pricing for CPU prefix %s (%s), skipping", prefix, product_name)
        return []
    cpu_cores = spec["cpu_cores"]
    offers: list[CatalogItem] = []
    for location in locations:
        item = CatalogItem(
            provider=CrusoeProvider.NAME,
            instance_name=product_name,
            location=location,
            price=round(cpu_cores * per_vcpu, 2),
            cpu=cpu_cores,
            memory=float(spec["memory_gb"]),
            gpu_vendor=None,
            gpu_count=0,
            gpu_name=None,
            gpu_memory=None,
            spot=False,
            disk_size=float(spec["disk_gb"]) if spec.get("disk_gb") else None,
            cpu_arch=_get_cpu_arch(spec),
            provider_data={"disk_gb": spec.get("disk_gb", 0)},
        )
        offers.append(item)
    return offers
