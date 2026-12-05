import json
from collections.abc import Iterator
from typing import Any

import pytest
import respx
from httpx import Response

from neurophic import AsyncNeurophic, Neurophic

BASE_URL = "https://api.test"


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEUROPHIC_API_KEY", raising=False)
    monkeypatch.delenv("NEUROPHIC_BASE_URL", raising=False)


@pytest.fixture
def api() -> Iterator[respx.MockRouter]:
    with respx.mock(base_url=BASE_URL, assert_all_called=False) as router:
        yield router


@pytest.fixture
def client() -> Neurophic:
    return Neurophic(api_key="nph_test", base_url=BASE_URL)


@pytest.fixture
def async_client() -> AsyncNeurophic:
    return AsyncNeurophic(api_key="nph_test", base_url=BASE_URL)


def queue_ingest(api: respx.MockRouter) -> respx.Route:
    return api.post("/v1/ingest").mock(return_value=Response(202, json={"id": "mem_1", "status": "queued"}))


def serve_retrieve(api: respx.MockRouter, markdown: str = "## Memories\n\nPrefers oat milk.") -> respx.Route:
    return api.post("/v1/retrieve").mock(return_value=Response(200, json={"result": markdown}))


def serve_context(api: respx.MockRouter, text: str = "- Prefers oat milk. (memory)") -> respx.Route:
    return api.post("/v1/context").mock(return_value=Response(200, json={"result": text}))


def fail(api: respx.MockRouter, path: str, status: int = 503) -> respx.Route:
    return api.post(path).mock(
        return_value=Response(status, json={"error": {"code": "SERVICE_UNAVAILABLE", "message": "Try again later"}})
    )


def sent_json(route: respx.Route) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(route.calls.last.request.content)
    return body
