import pytest

from gpuhunt import CatalogItem
from gpuhunt._internal.constraints import get_gpu_vendor
from integrity_tests.base import CatalogFileIntegrityTests


class TestCloudRiftCatalog(CatalogFileIntegrityTests):
    CATALOG_NAME = "cloudrift"

    def test_gpu_names_and_vendors(self, offers: list[CatalogItem]) -> None:
        for offer in offers:
            assert offer.gpu_name and offer.gpu_vendor, str(offer)
            assert get_gpu_vendor(offer.gpu_name) == offer.gpu_vendor, str(offer)

    def test_unique_variants_per_datacenter(self, offers: list[CatalogItem]) -> None:
        assert len({(o.instance_name, o.location) for o in offers}) == len(offers)

    # TODO: Add 3, 4, 5, ... 8
    @pytest.mark.parametrize("gpu_count", [1, 2])
    def test_gpu_count_present(self, gpu_count: int, offers: list[CatalogItem]) -> None:
        assert any(o.gpu_count == gpu_count for o in offers)
