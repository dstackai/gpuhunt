import pytest

from gpuhunt import AcceleratorVendor, CatalogItem
from gpuhunt._internal.constraints import find_accelerators
from gpuhunt.providers.nocthost import NoctHostProvider
from integrity_tests.base import OffersIntegrityTests


class TestNoctHostOffers(OffersIntegrityTests):
    @pytest.fixture(scope="class")
    def offers(self) -> list[CatalogItem]:
        return NoctHostProvider.from_env().get()

    def test_all_offers_have_gpus(self, offers: list[CatalogItem]) -> None:
        assert all(o.gpu_count > 0 for o in offers)

    def test_gpu_vendor_nvidia(self, offers: list[CatalogItem]) -> None:
        assert {o.gpu_vendor for o in offers} == {AcceleratorVendor.NVIDIA}

    def test_gpu_names_known(self, offers: list[CatalogItem]) -> None:
        for offer in offers:
            assert offer.gpu_name and find_accelerators(names=[offer.gpu_name]), str(offer)
