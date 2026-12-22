import warnings

import pytest

from gpuhunt import AcceleratorVendor, CatalogItem
from gpuhunt._internal.constraints import find_accelerators
from gpuhunt._internal.http import HTTPClient
from gpuhunt.providers.base import get_creds_env
from gpuhunt.providers.runcrate import GPU_MAP, INSTANCE_TYPES_URL, TIMEOUT, RuncrateProvider
from integrity_tests.base import OffersIntegrityTests


class TestRuncrateOffers(OffersIntegrityTests):
    @pytest.fixture(scope="class")
    @classmethod
    def offers(cls) -> list[CatalogItem]:
        return RuncrateProvider.from_env().get()

    def test_gpu_offers_present(self, offers: list[CatalogItem]) -> None:
        assert any(o.gpu_count > 0 for o in offers)

    def test_gpu_vendors_known(self, offers: list[CatalogItem]) -> None:
        vendors = {o.gpu_vendor for o in offers if o.gpu_count > 0}
        assert vendors
        assert vendors <= {
            AcceleratorVendor.NVIDIA,
            AcceleratorVendor.AMD,
            AcceleratorVendor.INTEL,
        }

    # Unknown types are skipped, so every published name must be a known accelerator
    def test_gpu_names_known(self, offers: list[CatalogItem]) -> None:
        for offer in offers:
            if offer.gpu_count > 0:
                assert offer.gpu_name and offer.gpu_vendor
                assert find_accelerators(names=[offer.gpu_name], vendors=[offer.gpu_vendor]), str(
                    offer
                )

    def test_disk_size_present(self, offers: list[CatalogItem]) -> None:
        assert all(o.disk_size for o in offers)

    def test_spot_not_present(self, offers: list[CatalogItem]) -> None:
        assert not any(o.spot for o in offers)


def test_real_world_runcrate_gpu_types():
    """Warn about live VM ``gpu_type`` values that would be skipped as unknown GPUs."""
    with HTTPClient(timeout=TIMEOUT, follow_redirects=True) as client:
        response = client.get(
            INSTANCE_TYPES_URL,
            headers={"Authorization": f"Bearer {get_creds_env('RUNCRATE_API_KEY')}"},
        )
    response.raise_for_status()
    unknown = {
        t["gpu_type"]
        for t in response.json()["data"]
        if t.get("deployment_type") == "vm"
        and t.get("term_only") is not True
        and t.get("port_mapped") is not True
        and t.get("gpu_count")
        and t.get("gpu_type")
        and t["gpu_type"] not in GPU_MAP
    }
    if unknown:
        warnings.warn(
            f"Found {len(unknown)} Runcrate VM GPU types without a known GPU name:\n"
            + "".join(f"- {name}\n" for name in sorted(unknown))
        )
