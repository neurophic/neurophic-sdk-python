"""The memory resource: list, get and delete."""

from __future__ import annotations

import pytest
import respx

from neurophic import InvalidResponseError, Neurophic, NotFoundError
from tests.helpers import MEMORY, envelope, json_response, last_request


def test_lists_memories_by_query_string_with_defaults_omitted(api: respx.MockRouter, client: Neurophic) -> None:
    route = api.get("/v1/memories").mock(
        return_value=json_response(200, {"memories": [MEMORY], "page": 1, "perPage": 20, "total": 1})
    )

    memories = client.memory.list("user-1")

    request = last_request(route)
    assert request.method == "GET"
    assert request.url.path == "/v1/memories"
    assert request.url.query == b"identifier=user-1"
    assert [memory.phase for memory in memories.memories] == ["long_term"]
    assert memories.per_page == 20
    assert memories.total == 1


def test_sends_page_and_per_page_when_provided(api: respx.MockRouter, client: Neurophic) -> None:
    route = api.get("/v1/memories").mock(
        return_value=json_response(200, {"memories": [], "page": 2, "perPage": 10, "total": 12})
    )

    memories = client.memory.list("user-1", page=2, per_page=10)

    assert last_request(route).url.query == b"identifier=user-1&page=2&perPage=10"
    assert (memories.page, memories.per_page, memories.total) == (2, 10, 12)


def test_gets_a_memory_by_id_via_query_scoped_get(api: respx.MockRouter, client: Neurophic) -> None:
    route = api.get("/v1/memories/mem_1").mock(return_value=json_response(200, MEMORY))

    memory = client.memory.get("mem_1", identifier="user-1")

    request = last_request(route)
    assert request.method == "GET"
    assert request.url.path == "/v1/memories/mem_1"
    assert request.url.query == b"identifier=user-1"
    assert "content-type" not in request.headers
    assert memory.id == "mem_1"


def test_url_encodes_memory_ids(api: respx.MockRouter, client: Neurophic) -> None:
    route = api.get(path__regex=r"/v1/memories/.*").mock(return_value=json_response(200, MEMORY))

    client.memory.get("../../v1/ingest", identifier="user-1")

    assert last_request(route).url.raw_path == b"/v1/memories/..%2F..%2Fv1%2Fingest?identifier=user-1"


def test_refuses_an_empty_memory_id(api: respx.MockRouter, client: Neurophic) -> None:
    route = api.get(path__regex=r"/v1/memories.*").mock(return_value=json_response(200, MEMORY))

    with pytest.raises(ValueError, match="memory_id is required"):
        client.memory.get("", identifier="user-1")
    with pytest.raises(ValueError, match="memory_id is required"):
        client.memory.delete("", identifier="user-1")

    assert not route.called


def test_deletes_a_memory_and_returns_nothing_on_204(api: respx.MockRouter, client: Neurophic) -> None:
    route = api.delete("/v1/memories/mem_1").mock(return_value=json_response(204, None))

    client.memory.delete("mem_1", identifier="user-1")

    request = last_request(route)
    assert request.method == "DELETE"
    assert request.url.query == b"identifier=user-1"
    assert request.content == b""


def test_only_sends_restore_previous_when_true(api: respx.MockRouter, client: Neurophic) -> None:
    route = api.delete(path__regex=r"/v1/memories/.*").mock(return_value=json_response(204, None))

    client.memory.delete("mem_1", identifier="user-1", restore_previous=True)
    client.memory.delete("mem_2", identifier="user-1")

    assert route.calls[0].request.url.query == b"identifier=user-1&restorePrevious=true"
    assert route.calls[1].request.url.query == b"identifier=user-1"


def test_raises_the_api_error_on_a_failed_delete(api: respx.MockRouter, client: Neurophic) -> None:
    api.delete("/v1/memories/mem_9").mock(return_value=json_response(404, envelope("NOT_FOUND", "No such memory")))

    with pytest.raises(NotFoundError) as raised:
        client.memory.delete("mem_9", identifier="user-1")

    assert raised.value.message == "No such memory"


def test_fails_loudly_when_a_result_field_has_the_wrong_type(api: respx.MockRouter, client: Neurophic) -> None:
    api.get("/v1/memories/mem_1").mock(return_value=json_response(200, {**MEMORY, "createdAt": "not a date"}))

    with pytest.raises(InvalidResponseError) as raised:
        client.memory.get("mem_1", identifier="user-1")

    assert raised.value.message.startswith("Unexpected response from the API: createdAt: ")
