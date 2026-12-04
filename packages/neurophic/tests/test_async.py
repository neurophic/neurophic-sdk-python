"""The async client: the same calls, awaited, through the same request layer."""

from __future__ import annotations

import httpx
import pytest
import respx

from neurophic import (
    AsyncNeurophic,
    InvalidResponseError,
    MemoryRole,
    NeurophicConnectionError,
    NeurophicTimeoutError,
    NotFoundError,
)
from tests.helpers import (
    MEMORY,
    STRUCTURED_RESULT,
    envelope,
    json_response,
    last_request,
    queued_ingest,
    sent_json,
    sent_timeout,
)


async def test_ingests_content_with_the_async_client(api: respx.MockRouter, async_client: AsyncNeurophic) -> None:
    route = queued_ingest(api)

    receipt = await async_client.ingest("user-1", "User prefers oat milk", role="assistant")

    assert receipt.id == "mem_1"
    assert sent_json(route) == {"identifier": "user-1", "content": "User prefers oat milk", "role": "assistant"}
    assert last_request(route).headers["authorization"] == "Bearer nph_test"


async def test_returns_the_context_string_with_the_async_client(
    api: respx.MockRouter, async_client: AsyncNeurophic
) -> None:
    api.post("/v1/context").mock(return_value=json_response(200, {"result": "- Prefers oat milk (memory)"}))

    assert await async_client.context("user-1", "coffee") == "- Prefers oat milk (memory)"


async def test_retrieves_markdown_and_structured_results_with_the_async_client(
    api: respx.MockRouter, async_client: AsyncNeurophic
) -> None:
    route = api.post("/v1/retrieve").mock(
        side_effect=[
            json_response(200, {"result": "## Memories"}),
            json_response(200, {"result": STRUCTURED_RESULT}),
        ]
    )

    markdown = await async_client.retrieve("user-1", "coffee")
    structured = await async_client.retrieve("user-1", "coffee", format="json")

    assert markdown == "## Memories"
    assert structured.memories[0].role is MemoryRole.USER
    assert sent_json(route) == {"identifier": "user-1", "query": "coffee", "format": "json"}


async def test_lists_gets_and_deletes_memories_with_the_async_client(
    api: respx.MockRouter, async_client: AsyncNeurophic
) -> None:
    api.get("/v1/memories").mock(
        return_value=json_response(200, {"memories": [MEMORY], "page": 1, "perPage": 20, "total": 1})
    )
    api.get("/v1/memories/mem_1").mock(return_value=json_response(200, MEMORY))
    delete = api.delete("/v1/memories/mem_1").mock(return_value=httpx.Response(204))

    memories = await async_client.memory.list("user-1")
    found = await async_client.memory.get("mem_1", identifier="user-1")
    await async_client.memory.delete("mem_1", identifier="user-1", restore_previous=True)

    assert memories.total == 1
    assert found.id == "mem_1"
    assert last_request(delete).url.query == b"identifier=user-1&restorePrevious=true"


async def test_raises_api_errors_with_the_async_client(api: respx.MockRouter, async_client: AsyncNeurophic) -> None:
    api.post("/v1/context").mock(return_value=json_response(404, envelope("NOT_FOUND", "No such memory")))

    with pytest.raises(NotFoundError) as raised:
        await async_client.context("user-1", "query")

    assert (raised.value.status_code, raised.value.code) == (404, "NOT_FOUND")


async def test_raises_on_unreadable_bodies_with_the_async_client(
    api: respx.MockRouter, async_client: AsyncNeurophic
) -> None:
    api.post("/v1/context").mock(return_value=httpx.Response(200, text="<html>"))

    with pytest.raises(InvalidResponseError):
        await async_client.context("user-1", "query")


async def test_maps_transport_failures_with_the_async_client(
    api: respx.MockRouter, async_client: AsyncNeurophic
) -> None:
    route = api.post("/v1/context").mock(side_effect=httpx.ReadTimeout("timed out"))

    with pytest.raises(NeurophicTimeoutError):
        await async_client.context("user-1", "query")

    route.side_effect = httpx.ConnectError("Could not resolve host")
    with pytest.raises(NeurophicConnectionError):
        await async_client.context("user-1", "query")


async def test_keeps_the_timeout_of_a_provided_async_http_client(api: respx.MockRouter) -> None:
    route = queued_ingest(api)

    async with (
        httpx.AsyncClient(timeout=httpx.Timeout(99)) as http,
        AsyncNeurophic(api_key="nph_test", http_client=http) as client,
    ):
        await client.ingest("user-1", "Content")

    assert sent_timeout(route)["read"] == 99.0


async def test_closes_its_own_async_http_client_and_leaves_a_provided_one_open() -> None:
    async with AsyncNeurophic(api_key="nph_test") as own:
        pass
    assert own._http.is_closed

    http = httpx.AsyncClient()
    async with AsyncNeurophic(api_key="nph_test", http_client=http):
        pass
    assert not http.is_closed
    await http.aclose()
