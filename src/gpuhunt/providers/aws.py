import copy
import csv
import datetime
import logging
import os
import re
import tempfile
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import islice
from typing import TypedDict, cast

import boto3
import httpx2
from botocore.config import Config
from botocore.exceptions import ClientError, ConnectTimeoutError, EndpointConnectionError

from gpuhunt._internal.constraints import correct_gpu_memory_gib
from gpuhunt._internal.http import HTTPClient
from gpuhunt._internal.models import AcceleratorVendor, CatalogItem, JSONObject, QueryFilter
from gpuhunt.providers.base import OfflineProvider

logger = logging.getLogger(__name__)


class AWSCatalogItemProviderData(TypedDict, total=False):
    zone_prices: dict[str, float]
    """
    Spot offers only: the spot price in each availability zone, by zone ID.
    Zone names differ between AWS accounts, zone IDs do not.
    The item's `price` is the lowest of them.
    """


EC2_PRICING_URL = (
    "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/index.csv"
)
DISCLAIMER_ROWS_SKIP = 5
# Retired (https://aws.amazon.com/ec2/previous-generation/)
# or unlisted instance types (https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-regions.html)
PREVIOUS_GENERATION_FAMILIES = [
    "a1.",
    "c1.",
    "c3.",
    "c4.",
    "g2.",
    "g3.",
    "g3s.",
    "g4ad.",
    "p3.",
    "i2.",
    "m1.",
    "m2.",
    "m3.",
    "p2.",
    "r3.",
    "r4.",
    "t1.",
    "cr1.",
    "hs1.",
]
PRICING_FILTERS = {
    "TermType": ["OnDemand"],
    "Tenancy": ["Shared"],
    "Operating System": ["Linux"],
    "CapacityStatus": ["Used"],
    "Unit": ["Hrs"],
    "Currency": ["USD"],
    "Pre Installed S/W": ["", "NA"],
    "MarketOption": ["OnDemand"],
}
# Values that a row must contain to have a chance of passing `PRICING_FILTERS`.
# The pricing file quotes every non-empty field, so the quoted value can be looked up
# in the raw row. Filters allowing more than one value are left to `_skip`.
PRICING_FILTERS_SUBSTRINGS = tuple(
    dict.fromkeys(f'"{values[0]}"' for values in PRICING_FILTERS.values() if len(values) == 1)
)
DESCRIBE_INSTANCES_LIMIT = 100
PRICING_DOWNLOAD_RETRIES = 3
PRICING_DOWNLOAD_CHUNK_SIZE = 1024 * 1024
# Spot prices are fetched per region. Keep enough workers to cover all regions
# at once, otherwise the slowest regions are fetched in several sequential waves.
SPOT_PRICE_WORKERS = 32
# AWS disruption workaround: if a request to one of these regions times out,
# skip that region and continue collecting the catalog.
TEMPORARILY_UNAVAILABLE_REGIONS = {
    "me-south-1",
}
# If this AWS account is not enabled in one of these regions,
# skip that region and continue collecting the catalog.
ACCOUNT_NOT_ENABLED_REGIONS = {
    "ap-southeast-5",
    "us-gov-west-1",
    "eu-south-1",
    "eu-south-2",
    "ap-southeast-3",
    "us-west-2-phx-1",
    "me-central-1",
    "il-central-1",
    "ap-southeast-4",
    "mx-central-1",
    "af-south-1",
    "ap-east-2",
    "us-gov-east-1",
    "ap-east-1",
    "ap-south-2",
    "ap-southeast-6",
    "eu-central-2",
    "ap-southeast-7",
    "ca-west-1",
    "me-south-1",
    "sa-west-1",
}
# An unreachable region endpoint would otherwise stall the collection for minutes: botocore
# defaults to a 60 second connect timeout and 5 attempts. Connecting to a healthy endpoint takes
# well under a second, so a dead one now costs about 20 seconds instead of five minutes.
EC2_CLIENT_CONFIG = Config(connect_timeout=5, retries={"mode": "standard", "max_attempts": 2})
GPU_NAME_MAPPING = {
    "RTX PRO 4500": "RTXPRO4500",
    "RTX PRO Server 6000": "RTXPRO6000",
}


class AWSProvider(OfflineProvider):
    """
    AWSProvider parses Bulk API index file for AmazonEC2 in all regions and fills missing GPU details

    Required IAM permissions:
    * `ec2:DescribeInstanceTypes`
    """

    NAME = "aws"

    def __init__(self, cache_path: str | None = None):
        if cache_path:
            self.cache_path = cache_path
        else:
            self.temp_dir = tempfile.TemporaryDirectory()
            self.cache_path = self.temp_dir.name + "/index.csv"
        self.ec2_api_regions = _get_ec2_api_regions()
        # todo aws creds
        self.preview_gpus = {
            "p4de.24xlarge": ("A100", 80.0),
        }

    def get(
        self,
        query_filter: QueryFilter | None = None,
        balance_resources: bool = True,
        apply_filter: bool = False,
    ) -> list[CatalogItem]:
        if not os.path.exists(self.cache_path):
            self._download_pricing_file()

        rows: list[_PricingRow] = []
        with open(self.cache_path, newline="") as f:
            for _ in range(DISCLAIMER_ROWS_SKIP):
                f.readline()
            reader: Iterable[dict[str, str]] = csv.DictReader(_prefilter_rows(f))
            for row in reader:
                if self._skip(row):
                    continue
                gpu_count = _parse_gpu_count(row["GPU"])
                if gpu_count is None:
                    continue
                rows.append(
                    _PricingRow(
                        instance_name=row["Instance Type"],
                        location=row["Region Code"],
                        price=float(row["PricePerUnit"]),
                        cpu=int(row["vCPU"]),
                        memory=_parse_memory(row["Memory"]),
                        gpu_count=gpu_count,
                    )
                )
        gpus = self._get_gpu_details(rows)
        offers = [_make_offer(row, gpus) for row in rows]
        if apply_filter:
            # Spot prices are fetched per instance type, so dropping the offers that are not
            # stored in the catalog before fetching them saves most of the requests.
            filtered_offers = self.filter(offers)
            logger.info(
                "Filtered out %s of %s offers before fetching spot prices",
                len(offers) - len(filtered_offers),
                len(offers),
            )
            offers = filtered_offers
        offers = self._with_spot_offers(offers)
        return sorted(offers, key=lambda i: i.price)

    def _skip(self, row: dict[str, str]) -> bool:
        if row["Instance Family"] == "Machine Learning ASIC Instances":
            return True
        if any(row["Instance Type"].startswith(family) for family in PREVIOUS_GENERATION_FAMILIES):
            return True
        for key, values in PRICING_FILTERS.items():
            if row[key] not in values:
                return True
        return False

    def _get_gpu_details(self, rows: list["_PricingRow"]) -> dict[str, tuple[str, float]]:
        """
        Returns GPU name and memory by instance type for GPU instance types
        """

        regions = defaultdict(list)
        non_ec2_api_regions = set()
        for row in rows:
            if row.gpu_count > 0 and row.instance_name not in self.preview_gpus:
                if row.location not in self.ec2_api_regions:
                    non_ec2_api_regions.add(row.location)
                    continue
                regions[row.location].append(row.instance_name)
        if non_ec2_api_regions:
            logger.info(
                "Skipping non-EC2 location codes for GPU details: %s",
                ", ".join(sorted(non_ec2_api_regions)),
            )

        gpus = copy.deepcopy(self.preview_gpus)
        while regions:
            region = max(regions, key=lambda r: len(regions[r]))
            instance_types = regions.pop(region)

            try:
                client = boto3.client("ec2", region_name=region, config=EC2_CLIENT_CONFIG)
                paginator = client.get_paginator("describe_instance_types")
                for offset in range(0, len(instance_types), DESCRIBE_INSTANCES_LIMIT):
                    logger.info("Fetching GPU details for %s (offset=%s)", region, offset)
                    pages = paginator.paginate(
                        InstanceTypes=instance_types[offset : offset + DESCRIBE_INSTANCES_LIMIT]
                    )
                    for page in pages:
                        for i in page["InstanceTypes"]:
                            if "GpuInfo" in i:
                                gpu = i["GpuInfo"]["Gpus"][0]
                                gpus[i["InstanceType"]] = (
                                    GPU_NAME_MAPPING.get(gpu["Name"]) or gpu["Name"],
                                    _get_gpu_memory_gib(
                                        gpu["Name"],
                                        gpu["MemoryInfo"]["SizeInMiB"],
                                        context=f"provider={self.NAME}, instance={i['InstanceType']}, "
                                        f"location={region}",
                                    ),
                                )
            except ConnectTimeoutError as e:
                if region in TEMPORARILY_UNAVAILABLE_REGIONS:
                    logger.warning(
                        "Skipping AWS region %s for GPU details due to temporary AWS regional disruption "
                        "(connect timeout): %s",
                        region,
                        e,
                    )
                    continue
                raise RuntimeError(f"Failed AWS GPU details fetch in region {region}: {e}") from e
            except ClientError as e:
                code = e.response.get("Error", {}).get("Code")
                if code == "AuthFailure" and region in ACCOUNT_NOT_ENABLED_REGIONS:
                    logger.warning(
                        "Skipping AWS region %s for GPU details because account is not enabled "
                        "in this region (AuthFailure): %s",
                        region,
                        e,
                    )
                    continue
                raise RuntimeError(f"Failed AWS GPU details fetch in region {region}: {e}") from e
            except EndpointConnectionError as e:
                if region in ACCOUNT_NOT_ENABLED_REGIONS:
                    logger.warning(
                        "Skipping AWS region %s for GPU details because account is not enabled "
                        "in this region (EndpointConnectionError): %s",
                        region,
                        e,
                    )
                    continue
                raise RuntimeError(f"Failed AWS GPU details fetch in region {region}: {e}") from e

            regions = {
                region: left
                for region, names in regions.items()
                if (left := [i for i in names if i not in instance_types])
            }
        return gpus

    def _add_spots_worker(
        self, region: str, instance_types: set[str]
    ) -> dict[tuple[str, str], dict[str | None, float]]:
        """
        Returns the current spot price in each availability zone, by zone ID,
        for each instance type offered as spot in the region.
        The price of a record without a zone ID is under `None`.
        """
        spot_prices = dict()
        logger.info("Fetching spot prices for %s (%s instance types)", region, len(instance_types))
        started_at = time.monotonic()
        try:
            client = boto3.client(  # todo creds
                "ec2", region_name=region, config=EC2_CLIENT_CONFIG
            )
            pages = client.get_paginator("describe_spot_price_history").paginate(
                Filters=[
                    {
                        "Name": "product-description",
                        "Values": ["Linux/UNIX"],
                    }
                ],
                InstanceTypes=list(instance_types),
                StartTime=datetime.datetime.now(tz=datetime.UTC),
            )

            instance_prices: defaultdict[str, dict[str | None, float]] = defaultdict(dict)
            for page in pages:
                for item in page["SpotPriceHistory"]:
                    zone_prices = instance_prices[item["InstanceType"]]
                    zone_id = item.get("AvailabilityZoneId")
                    price = float(item["SpotPrice"])
                    zone_prices[zone_id] = min(price, zone_prices.get(zone_id, price))
            for instance_type, zone_prices in instance_prices.items():
                spot_prices[(instance_type, region)] = zone_prices
        except ConnectTimeoutError as e:
            if region in TEMPORARILY_UNAVAILABLE_REGIONS:
                logger.warning(
                    "Skipping AWS region %s for spot prices due to temporary AWS regional disruption "
                    "(connect timeout): %s",
                    region,
                    e,
                )
                return {}
            raise RuntimeError(f"Failed AWS spot price fetch in region {region}: {e}") from e
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code")
            if code == "AuthFailure" and region in ACCOUNT_NOT_ENABLED_REGIONS:
                logger.warning(
                    "Skipping AWS region %s for spot prices because account is not enabled "
                    "in this region (AuthFailure): %s",
                    region,
                    e,
                )
                return {}
            raise RuntimeError(f"Failed AWS spot price fetch in region {region}: {e}") from e
        except EndpointConnectionError as e:
            if region in ACCOUNT_NOT_ENABLED_REGIONS:
                logger.warning(
                    "Skipping AWS region %s for spot prices because account is not enabled "
                    "in this region (EndpointConnectionError): %s",
                    region,
                    e,
                )
                return {}
            raise RuntimeError(f"Failed AWS spot price fetch in region {region}: {e}") from e
        logger.info(
            "Fetched %s spot prices for %s in %.1fs",
            len(spot_prices),
            region,
            time.monotonic() - started_at,
        )
        return spot_prices

    def _download_pricing_file(self) -> None:
        logger.info("Downloading EC2 prices to %s", self.cache_path)
        temp_cache_path = f"{self.cache_path}.part"
        with HTTPClient(timeout=20, follow_redirects=True) as client:
            for attempt in range(1, PRICING_DOWNLOAD_RETRIES + 1):
                try:
                    _download_file(client, EC2_PRICING_URL, temp_cache_path)
                    os.replace(temp_cache_path, self.cache_path)
                    return
                except (httpx2.HTTPError, OSError) as e:
                    if os.path.exists(temp_cache_path):
                        os.remove(temp_cache_path)
                    if attempt == PRICING_DOWNLOAD_RETRIES:
                        raise RuntimeError(
                            f"Failed to download AWS pricing file after {PRICING_DOWNLOAD_RETRIES} "
                            f"attempts: {e}"
                        ) from e
                    logger.warning(
                        "Failed to download AWS pricing file (attempt %s/%s), retrying: %s",
                        attempt,
                        PRICING_DOWNLOAD_RETRIES,
                        e,
                    )

    def _with_spot_offers(self, offers: list[CatalogItem]) -> list[CatalogItem]:
        region_instances = defaultdict(set)
        non_ec2_api_regions = set()
        for offer in offers:
            if offer.location not in self.ec2_api_regions:
                non_ec2_api_regions.add(offer.location)
                continue
            region_instances[offer.location].add(offer.instance_name)
        if non_ec2_api_regions:
            logger.info(
                "Skipping non-EC2 location codes for spot prices: %s",
                ", ".join(sorted(non_ec2_api_regions)),
            )

        spot_prices = dict()
        with ThreadPoolExecutor(max_workers=SPOT_PRICE_WORKERS) as executor:
            future_to_region = {}
            for region, instance_types in region_instances.items():
                future = executor.submit(self._add_spots_worker, region, instance_types)
                future_to_region[future] = region
            for future in as_completed(future_to_region):
                spot_prices.update(future.result())

        spot_offers: list[CatalogItem] = []
        for offer in offers:
            zone_prices = spot_prices.get((offer.instance_name, offer.location))
            if zone_prices is None:
                continue
            spot_offer = copy.deepcopy(offer)
            spot_offer.spot = True
            # The price differs between zones: the item gets the lowest one,
            # and `provider_data` has the price of each zone, if every zone is known.
            spot_offer.price = min(zone_prices.values())
            zone_id_prices = {zone: price for zone, price in zone_prices.items() if zone}
            if len(zone_id_prices) == len(zone_prices):
                spot_offer.provider_data = cast(
                    JSONObject, AWSCatalogItemProviderData(zone_prices=zone_id_prices)
                )
            spot_offers.append(spot_offer)
        return offers + spot_offers

    @classmethod
    def filter(cls, offers: list[CatalogItem]) -> list[CatalogItem]:
        return [
            i
            for i in offers
            if any(
                i.instance_name.startswith(family)
                for family in [
                    "m7i.",
                    "c7i.",
                    "r7i.",
                    "t3.",
                    "t2.small",
                    "c5.",
                    "m5.",
                    "p6-b300.",
                    "p6-b200.",
                    "p5.",
                    "p5e.",
                    "p5en.",
                    "p4d.",
                    "p4de.",
                    "g7.",
                    "g7e.",
                    "g6.",
                    "g6e.",
                    "gr6.",
                    "g5.",
                    "g4dn.",
                ]
            )
        ]


def _download_file(client: HTTPClient, url: str, path: str) -> None:
    with client.stream("GET", url) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_bytes(chunk_size=PRICING_DOWNLOAD_CHUNK_SIZE):
                f.write(chunk)


@dataclass(frozen=True)
class _PricingRow:
    instance_name: str
    location: str
    price: float
    cpu: int
    memory: float
    gpu_count: int


def _make_offer(row: _PricingRow, gpus: dict[str, tuple[str, float]]) -> CatalogItem:
    gpu_count = row.gpu_count
    gpu_name = None
    gpu_memory = None
    if gpu_count > 0:
        if row.instance_name in gpus:
            gpu_name, gpu_memory = gpus[row.instance_name]
        else:
            logger.warning(
                "GPU info not available for instance type %s, skipping GPU details",
                row.instance_name,
            )
            gpu_count = 0
    return CatalogItem(
        provider=AWSProvider.NAME,
        instance_name=row.instance_name,
        location=row.location,
        price=row.price,
        cpu=row.cpu,
        memory=row.memory,
        gpu_vendor=AcceleratorVendor.NVIDIA if gpu_count else None,
        gpu_count=gpu_count,
        spot=False,
        gpu_name=gpu_name,
        gpu_memory=gpu_memory,
        disk_size=None,
    )


def _get_gpu_memory_gib(
    gpu_name: str, reported_memory_mib: int, *, context: str | None = None
) -> int:
    """Resolve the EC2 model name and normalize its per-device MiB to whole GiB."""
    gpu_name = GPU_NAME_MAPPING.get(gpu_name, gpu_name)
    return correct_gpu_memory_gib(gpu_name, reported_memory_mib, context=context)


def _prefilter_rows(lines: Iterable[str]) -> Iterator[str]:
    """
    Yields the header row followed by only the rows that may pass `PRICING_FILTERS`.

    Testing raw rows for the filter values is several times cheaper than parsing every
    row of the pricing file as CSV, as only a fraction of a percent of rows pass.
    """

    lines = iter(lines)
    yield from islice(lines, 1)
    for line in lines:
        if all(substring in line for substring in PRICING_FILTERS_SUBSTRINGS):
            yield line


def _parse_memory(s: str) -> float:
    r = re.match(r"^([0-9.]+) GiB$", s)
    if r is None:
        raise ValueError(f"Cannot parse memory: {s!r}")
    return float(r.group(1))


def _parse_gpu_count(s: str) -> int | None:
    if not s:
        return 0
    count = float(s)
    if count < 1:
        # AWS fractional GPUs not supported
        return None
    return int(count)


def _get_ec2_api_regions() -> set[str]:
    session = boto3.session.Session()
    return {
        region
        for partition in session.get_available_partitions()
        for region in session.get_available_regions("ec2", partition_name=partition)
    }
