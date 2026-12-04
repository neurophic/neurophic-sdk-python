"""Ingest, context and retrieve: what goes on the wire and what comes back."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest
import respx
from pydantic import ValidationError

from neurophic import InvalidResponseError, MemoryRole, Neurophic, RerankMode
from tests.helpers import STRUCTURED_RESULT, json_response, last_request, queued_ingest, sent_json


def test_ingests_content_and_returns_the_queued_receipt(api: respx.MockRouter, client: Neurophic) -> None:
    route = queued_ingest(api)

    receipt = client.ingest("user-1", "User prefers oat milk")

    assert receipt.id == "mem_1"
    assert receipt.status == "queued"
    assert last_request(route).method == "POST"
    assert sent_json(route) == {"identifier": "user-1", "content": "User prefers oat milk"}


def test_sends_name_occurred_at_and_role_when_provided(api: respx.MockRouter, client: Neurophic) -> None:
    route = queued_ingest(api)

    client.ingest(
        "user-1",
        "Suggested the Cotswold Way",
        name="Ada",
        occurred_at="2026-03-14T10:30:00Z",
        role=MemoryRole.ASSISTANT,
    )

    assert sent_json(route) == {
        "identifier": "user-1",
        "name": "Ada",
        "content": "Suggested the Cotswold Way",
        "occurredAt": "2026-03-14T10:30:00Z",
        "role": "assistant",
    }


def test_accepts_roles_as_plain_strings(api: respx.MockRouter, client: Neurophic) -> None:
    route = queued_ingest(api)

    client.ingest("user-1", "Suggested the Cotswold Way", role="assistant")

    assert sent_json(route)["role"] == "assistant"


def test_sends_datetimes_as_iso_8601_to_the_millisecond(api: respx.MockRouter, client: Neurophic) -> None:
    route = queued_ingest(api)

    client.ingest(
        "user-1",
        "Moved to Bath",
        occurred_at=datetime(2026, 3, 14, 10, 30, 0, 250000, tzinfo=timezone(timedelta(hours=1))),
    )

    assert sent_json(route)["occurredAt"] == "2026-03-14T10:30:00.250+01:00"


def test_sends_naive_datetimes_as_utc(api: respx.MockRouter, client: Neurophic) -> None:
    route = queued_ingest(api)

    client.ingest("user-1", "Moved to Bath", occurred_at=datetime(2026, 3, 14, 10, 30))

    assert sent_json(route)["occurredAt"] == "2026-03-14T10:30:00.000+00:00"


def test_returns_the_context_string(api: respx.MockRouter, client: Neurophic) -> None:
    route = api.post("/v1/context").mock(
        return_value=json_response(200, {"result": "- Prefers oat milk (memory, 2026-09-01)"})
    )

    assert client.context("user-1", "coffee") == "- Prefers oat milk (memory, 2026-09-01)"
    assert sent_json(route) == {"identifier": "user-1", "query": "coffee"}


def test_sends_the_context_search_options(api: respx.MockRouter, client: Neurophic) -> None:
    route = api.post("/v1/context").mock(return_value=json_response(200, {"result": ""}))

    client.context("user-1", "coffee", roles=[MemoryRole.USER, "assistant"], sources=True, rerank=RerankMode.FAST)

    assert sent_json(route) == {
        "identifier": "user-1",
        "query": "coffee",
        "roles": ["user", "assistant"],
        "sources": True,
        "rerank": "fast",
    }


def test_retrieves_markdown_without_sending_a_format_field(api: respx.MockRouter, client: Neurophic) -> None:
    route = api.post("/v1/retrieve").mock(return_value=json_response(200, {"result": "## Memories"}))

    result = client.retrieve("user-1", "coffee", goal="make breakfast", limit=10)

    assert result == "## Memories"
    assert sent_json(route) == {"identifier": "user-1", "query": "coffee", "goal": "make breakfast", "limit": 10}


def test_sends_every_retrieve_option(api: respx.MockRouter, client: Neurophic) -> None:
    route = api.post("/v1/retrieve").mock(return_value=json_response(200, {"result": "## Memories"}))

    client.retrieve(
        "user-1",
        "coffee",
        since="2026-08-01",
        until=datetime(2026, 8, 31, 23, 59, 59, tzinfo=timezone.utc),
        roles=(MemoryRole.ASSISTANT,),
        reference_date=date(2026, 8, 19),
        sources=True,
        rerank="thorough",
    )

    assert sent_json(route) == {
        "identifier": "user-1",
        "query": "coffee",
        "since": "2026-08-01",
        "until": "2026-08-31T23:59:59.000+00:00",
        "roles": ["assistant"],
        "referenceDate": "2026-08-19",
        "sources": True,
        "rerank": "thorough",
    }


def test_retrieves_structured_results_with_format_json(api: respx.MockRouter, client: Neurophic) -> None:
    route = api.post("/v1/retrieve").mock(return_value=json_response(200, {"result": STRUCTURED_RESULT}))

    result = client.retrieve("user-1", "coffee", format="json", sources=True)

    assert sent_json(route) == {"identifier": "user-1", "query": "coffee", "format": "json", "sources": True}

    first, second = result.memories
    assert first.id == "mem_1"
    assert first.relevance == 0.91
    assert first.caused_by == ["Became lactose intolerant"]
    assert first.created_at == datetime(2026, 9, 1, 10, tzinfo=timezone.utc)
    assert first.occurred_at.date() == date(2026, 8, 30)
    assert first.event_date is None
    assert first.role is MemoryRole.USER
    assert first.role.value == "user"
    assert str(first.role) == "user"
    assert first.source_id == "src_1"
    assert second.event_date == date(2026, 9, 5)
    assert second.role is MemoryRole.ASSISTANT
    assert second.source_id is None

    assert [observation.id for observation in result.observations] == ["obs_1"]
    assert result.observations[0].role is MemoryRole.USER
    assert result.patterns[0].confidence == 0.7
    assert result.patterns[0].updated_at.date() == date(2026, 9, 4)
    assert result.sources[0].role is MemoryRole.USER
    assert result.sources[0].content == "Oat milk for me, always."


def test_leaves_relevance_none_on_reranked_results(api: respx.MockRouter, client: Neurophic) -> None:
    reranked = {
        "memories": [{**STRUCTURED_RESULT["memories"][0], "relevance": None}],
        "observations": [],
        "patterns": [{**STRUCTURED_RESULT["patterns"][0], "relevance": None}],
        "sources": [],
    }
    route = api.post("/v1/retrieve").mock(return_value=json_response(200, {"result": reranked}))

    result = client.retrieve("user-1", "coffee", format="json", rerank=RerankMode.FAST)

    assert sent_json(route)["rerank"] == "fast"
    assert result.memories[0].relevance is None
    assert result.patterns[0].relevance is None


def test_parses_an_empty_structured_result(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/retrieve").mock(return_value=json_response(200, {"result": {}}))

    result = client.retrieve("user-1", "coffee", format="json")

    assert (result.memories, result.observations, result.patterns, result.sources) == ([], [], [], [])


def test_keeps_fields_the_api_adds_later(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/ingest").mock(return_value=json_response(202, {"id": "mem_1", "status": "queued", "newField": "x"}))

    receipt = client.ingest("user-1", "Content")

    assert receipt.model_dump(by_alias=True) == {"id": "mem_1", "status": "queued", "newField": "x"}


def test_keeps_a_role_this_version_does_not_know_as_text(api: respx.MockRouter, client: Neurophic) -> None:
    memory = {**STRUCTURED_RESULT["memories"][0], "role": "system"}
    api.post("/v1/retrieve").mock(
        return_value=json_response(200, {"result": {**STRUCTURED_RESULT, "memories": [memory]}})
    )

    result = client.retrieve("user-1", "coffee", format="json")

    assert result.memories[0].role == "system"
    assert type(result.memories[0].role) is str
    assert result.sources[0].role is MemoryRole.USER


def test_fails_loudly_when_a_result_field_has_the_wrong_type(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/ingest").mock(return_value=json_response(202, {"id": 123, "status": "queued"}))

    with pytest.raises(InvalidResponseError) as raised:
        client.ingest("user-1", "Content")

    assert raised.value.status_code == 202
    assert raised.value.code == "INVALID_RESPONSE"
    assert raised.value.message.startswith("Unexpected response from the API: id: ")
    assert raised.value.body == {"id": 123, "status": "queued"}
    assert isinstance(raised.value.__cause__, ValidationError)


def test_fails_loudly_when_markdown_was_asked_for_but_json_came_back(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/retrieve").mock(return_value=json_response(200, {"result": STRUCTURED_RESULT}))

    with pytest.raises(InvalidResponseError) as raised:
        client.retrieve("user-1", "coffee")

    assert raised.value.message.startswith("Unexpected response from the API: result: ")


def test_fails_loudly_when_json_was_asked_for_but_markdown_came_back(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/retrieve").mock(return_value=json_response(200, {"result": "## Memories"}))

    with pytest.raises(InvalidResponseError) as raised:
        client.retrieve("user-1", "coffee", format="json")

    assert raised.value.message.startswith("Unexpected response from the API: result: ")


def test_rejects_a_format_that_is_neither_markdown_nor_json(api: respx.MockRouter, client: Neurophic) -> None:
    route = api.post("/v1/retrieve").mock(return_value=json_response(200, {"result": "## Memories"}))

    with pytest.raises(ValueError, match='format must be "markdown" or "json"'):
        client.retrieve("user-1", "coffee", format="JSON")  # type: ignore[call-overload]

    assert not route.called
