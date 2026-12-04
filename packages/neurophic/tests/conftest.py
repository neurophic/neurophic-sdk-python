from __future__ import annotations

from collections.abc import AsyncIterator, Iterator

import pytest
import respx

from neurophic import AsyncNeurophic, Neurophic
from tests.helpers import BASE_URL


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The client reads these at construction; a developer's shell must not change what the tests see."""
    monkeypatch.delenv("NEUROPHIC_API_KEY", raising=False)
    monkeypatch.delenv("NEUROPHIC_BASE_URL", raising=False)


@pytest.fixture
def api() -> Iterator[respx.MockRouter]:
    with respx.mock(base_url=BASE_URL, assert_all_called=False) as router:
        yield router


@pytest.fixture
def client() -> Iterator[Neurophic]:
    with Neurophic(api_key="nph_test") as client:
        yield client


@pytest.fixture
async def async_client() -> AsyncIterator[AsyncNeurophic]:
    async with AsyncNeurophic(api_key="nph_test") as client:
        yield client
