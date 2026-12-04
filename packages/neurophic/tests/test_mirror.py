"""The async client is the sync client, awaited: same options, same signatures, same documentation."""

from __future__ import annotations

import inspect

import pytest

from neurophic import AsyncMemoryResource, AsyncNeurophic, MemoryResource, Neurophic

PAIRS = [
    *((Neurophic, AsyncNeurophic, name) for name in ("ingest", "context", "retrieve")),
    *((MemoryResource, AsyncMemoryResource, name) for name in ("list", "get", "delete")),
]


@pytest.mark.parametrize(
    ("sync_class", "async_class", "name"),
    PAIRS,
    ids=[f"{sync_class.__name__}.{name}" for sync_class, _, name in PAIRS],
)
def test_the_async_client_mirrors_the_sync_client(
    sync_class: type[object], async_class: type[object], name: str
) -> None:
    sync_method = getattr(sync_class, name)
    async_method = getattr(async_class, name)

    assert inspect.signature(sync_method) == inspect.signature(async_method)
    assert sync_method.__doc__ == async_method.__doc__


def test_the_clients_take_the_same_options() -> None:
    sync_options = inspect.signature(Neurophic.__init__).parameters
    async_options = inspect.signature(AsyncNeurophic.__init__).parameters

    assert list(sync_options) == list(async_options)
