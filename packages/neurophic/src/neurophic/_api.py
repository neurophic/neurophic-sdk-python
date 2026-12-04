"""How each call is built and read, shared by the sync and async clients.

A call is a `Request` that carries its own reader. A client sends it and hands the response to
`request.read`, so the two clients differ only in how they send.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum
from typing import Any, Generic, TypeVar
from urllib.parse import quote

import httpx
import pydantic
from pydantic import BaseModel

from ._version import __version__
from .errors import InvalidResponseError, error_from_response
from .types import (
    DateInput,
    IngestResult,
    MemoryList,
    MemorySummary,
    RerankInput,
    RetrieveFormat,
    RetrieveResult,
    RoleInput,
)

T = TypeVar("T")
ModelT = TypeVar("ModelT", bound=BaseModel)


@dataclass(frozen=True)
class Request(Generic[T]):
    """One call: where it goes, what it carries, and how its response is read."""

    method: str
    path: str
    read: Callable[[httpx.Response], T]
    json: dict[str, Any] | None = None
    params: dict[str, str] | None = None


def headers(api_key: str) -> dict[str, str]:
    """The headers every request carries."""
    return {
        "Authorization": f"Bearer {api_key}",
        "User-Agent": f"neurophic-python/{__version__}",
        "Accept": "application/json",
    }


# The calls


def ingest(
    *,
    identifier: str,
    content: str,
    name: str | None,
    occurred_at: DateInput | None,
    role: RoleInput | None,
) -> Request[IngestResult]:
    return Request(
        "POST",
        "/v1/ingest",
        read=as_model(IngestResult),
        json=json_body(
            {
                "identifier": identifier,
                "name": name,
                "content": content,
                "occurredAt": occurred_at,
                "role": role,
            }
        ),
    )


def context(
    *,
    identifier: str,
    query: str,
    roles: Sequence[RoleInput] | None,
    sources: bool,
    rerank: RerankInput | None,
) -> Request[str]:
    return Request(
        "POST",
        "/v1/context",
        read=read_text,
        json=json_body(
            {
                "identifier": identifier,
                "query": query,
                "roles": roles,
                "sources": True if sources else None,
                "rerank": rerank,
            }
        ),
    )


def retrieve(
    *,
    identifier: str,
    query: str,
    goal: str | None,
    since: DateInput | None,
    until: DateInput | None,
    roles: Sequence[RoleInput] | None,
    limit: int | None,
    reference_date: DateInput | None,
    format: RetrieveFormat,
    sources: bool,
    rerank: RerankInput | None,
) -> Request[str | RetrieveResult]:
    if format not in ("markdown", "json"):
        raise ValueError('format must be "markdown" or "json".')
    read: Callable[[httpx.Response], str | RetrieveResult] = read_structured if format == "json" else read_text
    return Request(
        "POST",
        "/v1/retrieve",
        read=read,
        json=json_body(
            {
                "identifier": identifier,
                "query": query,
                "goal": goal,
                "since": since,
                "until": until,
                "roles": roles,
                "limit": limit,
                "referenceDate": reference_date,
                "format": "json" if format == "json" else None,
                "sources": True if sources else None,
                "rerank": rerank,
            }
        ),
    )


def list_memories(*, identifier: str, page: int | None, per_page: int | None) -> Request[MemoryList]:
    return Request(
        "GET",
        "/v1/memories",
        read=as_model(MemoryList),
        params=query_params({"identifier": identifier, "page": page, "perPage": per_page}),
    )


def get_memory(*, memory_id: str, identifier: str) -> Request[MemorySummary]:
    return Request(
        "GET",
        memory_path(memory_id),
        read=as_model(MemorySummary),
        params=query_params({"identifier": identifier}),
    )


def delete_memory(*, memory_id: str, identifier: str, restore_previous: bool) -> Request[None]:
    return Request(
        "DELETE",
        memory_path(memory_id),
        read=read_empty,
        params=query_params({"identifier": identifier, "restorePrevious": True if restore_previous else None}),
    )


def memory_path(memory_id: str) -> str:
    if not memory_id:
        raise ValueError("memory_id is required.")
    return f"/v1/memories/{quote(memory_id, safe='')}"


# How arguments go on the wire


def json_body(fields: Mapping[str, Any]) -> dict[str, Any]:
    """The body with None fields left out, so the API applies its own defaults."""
    return {key: encode(value) for key, value in fields.items() if value is not None}


def query_params(fields: Mapping[str, Any]) -> dict[str, str]:
    """The query string with None fields left out; booleans go as `true` and `false`."""
    return {key: _query_value(value) for key, value in fields.items() if value is not None}


def _query_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(encode(value))


def encode(value: Any) -> Any:
    """The wire form of an argument: dates as ISO 8601, enums as their value, sequences item by item."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat(timespec="milliseconds")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Sequence) and not isinstance(value, str):
        return [encode(item) for item in value]
    return value


# How responses are read


class _TextResponse(BaseModel):
    """The envelope of `context`, and of `retrieve` as Markdown."""

    result: str


class _StructuredResponse(BaseModel):
    """The envelope of `retrieve` as JSON."""

    result: RetrieveResult


def as_model(model: type[ModelT]) -> Callable[[httpx.Response], ModelT]:
    """A reader that parses the whole body as `model`."""

    def read(response: httpx.Response) -> ModelT:
        return parse(response, model)

    return read


def read_text(response: httpx.Response) -> str:
    return parse(response, _TextResponse).result


def read_structured(response: httpx.Response) -> RetrieveResult:
    return parse(response, _StructuredResponse).result


def read_empty(response: httpx.Response) -> None:
    """A successful response with no body, as `DELETE` returns."""
    check(response)


def parse(response: httpx.Response, model: type[ModelT]) -> ModelT:
    """The body of a successful response as `model`.

    Raises:
        NeurophicError: For any status outside the 2xx range.
        InvalidResponseError: For a body that is not JSON, or not the shape `model` expects.
    """
    data = _json(response)
    if data is None:
        raise InvalidResponseError("Expected a JSON body.", status_code=response.status_code)
    try:
        return model.model_validate(data)
    except pydantic.ValidationError as error:
        raise InvalidResponseError(_describe(error), status_code=response.status_code, body=data) from error


def check(response: httpx.Response) -> None:
    """Raises `NeurophicError` for any status outside the 2xx range."""
    if not response.is_success:
        raise error_from_response(response)


def _json(response: httpx.Response) -> Any:
    check(response)
    if response.status_code == 204 or not response.content:
        return None
    try:
        return response.json()
    except ValueError as error:
        raise InvalidResponseError(
            "Expected a JSON body.", status_code=response.status_code, body=response.text
        ) from error


def _describe(error: pydantic.ValidationError) -> str:
    """The first problem pydantic found, as one line naming the field."""
    first = error.errors()[0]
    where = ".".join(str(part) for part in first["loc"])
    detail = f"{where}: {first['msg']}" if where else first["msg"]
    return f"Unexpected response from the API: {detail}."
