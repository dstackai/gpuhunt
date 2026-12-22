import warnings

import pytest

from gpuhunt import CatalogItem
from gpuhunt._internal.http import HTTPClient
from gpuhunt.providers.vastai import VastAIProvider, get_dstack_gpu_name, get_vastai_gpu_names
from integrity_tests.base import OffersIntegrityTests


class TestVastAIOffers(OffersIntegrityTests):
    @pytest.fixture(scope="class")
    def offers(self) -> list[CatalogItem]:
        return VastAIProvider.from_env().get()


def test_real_world_vastai_offers():
    """Test that GPU name conversion works correctly for all real-world offers from Vast.ai."""
    # Get all offers from Vast.ai
    with HTTPClient(timeout=10, follow_redirects=True) as client:
        response = client.post("https://cloud.vast.ai/api/v0/bundles/", json={"limit": 3000})
    response.raise_for_status()
    offers = response.json()["offers"]

    # Track unique GPU names and their conversions
    unique_gpu_names = set()
    conversion_issues = set()

    for offer in offers:
        vastai_gpu_name = offer["gpu_name"]
        if not vastai_gpu_name:
            continue

        unique_gpu_names.add(vastai_gpu_name)

        # Convert to dstack format and back
        dstack_name = get_dstack_gpu_name(vastai_gpu_name)
        vastai_names = get_vastai_gpu_names(dstack_name)

        # Check if the original name is in the converted back list
        if vastai_gpu_name not in vastai_names:
            conversion_issues.add(vastai_gpu_name)

    # Print statistics about mismatched GPUs
    if conversion_issues:
        warning_msg = f"Found {len(conversion_issues)} GPU names without valid mapping:\n"
        for gpu_name in sorted(conversion_issues):
            warning_msg += f"- {gpu_name}\n"
        warnings.warn(warning_msg)
