"""The sync and async clients."""

from __future__ import annotations

import os
from collections.abc import Sequence
from types import TracebackType
from typing import Any, Literal, TypeVar, overload

import httpx

from . import _api
from .errors import NeurophicConnectionError, NeurophicTimeoutError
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

DEFAULT_BASE_URL = "https://api.neurophic.ai"
DEFAULT_TIMEOUT = 30.0

T = TypeVar("T")


class NotGiven:
    """The default for an option, so that an explicit `None` can mean something else."""

    def __repr__(self) -> str:
        return "NOT_GIVEN"


NOT_GIVEN = NotGiven()


def _resolve_api_key(api_key: str | None) -> str:
    key = api_key or os.environ.get("NEUROPHIC_API_KEY")
    if not key:
        raise ValueError(
            "api_key is required. Pass it to the constructor or set the NEUROPHIC_API_KEY environment variable."
        )
    return key


def _resolve_base_url(base_url: str | None) -> str:
    return (base_url or os.environ.get("NEUROPHIC_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")


class Neurophic:
    """Client for the Neurophic memory API.

    Args:
        api_key: A project key. Falls back to the `NEUROPHIC_API_KEY` environment variable.
        base_url: Where requests go. Falls back to the `NEUROPHIC_BASE_URL` environment variable,
            then the production API.
        timeout: Seconds the client waits for each step of a request, an `httpx.Timeout`, or `None`
            for no limit. Defaults to 30 seconds, or to the timeout of an `http_client` you pass.
        http_client: Your own `httpx.Client`, for a proxy or event hooks. It keeps its own timeout
            unless you set `timeout`, and is yours to close. The client never retries; add your own
            backoff if you need it.

    Raises:
        ValueError: When no API key is given and `NEUROPHIC_API_KEY` is not set.

    Use it as a context manager, or call `close()`, to release the connection pool.
    """

    memory: MemoryResource
    """List, get and delete stored memories."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | httpx.Timeout | NotGiven | None = NOT_GIVEN,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._headers = _api.headers(_resolve_api_key(api_key))
        self._base_url = _resolve_base_url(base_url)
        self._http = http_client if http_client is not None else httpx.Client(timeout=DEFAULT_TIMEOUT)
        self._owns_http = http_client is None
        self._timeout = self._http.timeout if isinstance(timeout, NotGiven) else httpx.Timeout(timeout)
        self.memory = MemoryResource(self)

    def ingest(
        self,
        identifier: str,
        content: str,
        *,
        name: str | None = None,
        occurred_at: DateInput | None = None,
        role: RoleInput | None = None,
    ) -> IngestResult:
        """Store a memory. The write is queued and processed in the background.

        Args:
            identifier: Your end-user id, 1-500 characters.
            content: The text to remember, 1-10,000 characters.
            name: Display name for the identifier, 1-100 characters, no line breaks.
            occurred_at: When the content was said. Now when omitted; set it when backfilling
                history, oldest first.
            role: Who said it; the person when omitted. What the assistant says never replaces
                what the person said.

        Raises:
            NeurophicError: When the API refuses the write, or cannot be reached.
        """
        return self._call(
            _api.ingest(identifier=identifier, content=content, name=name, occurred_at=occurred_at, role=role)
        )

    def context(
        self,
        identifier: str,
        query: str,
        *,
        roles: Sequence[RoleInput] | None = None,
        sources: bool = False,
        rerank: RerankInput | None = None,
    ) -> str:
        """A short, prompt-ready block of the memories relevant to a query; empty when none are.

        Args:
            identifier: Your end-user id.
            query: What the user is asking about, 1-2,000 characters.
            roles: Whose words to include; the person's own when omitted.
            sources: Also include the original turns the memories were taken from, each once.
            rerank: A second ranking stage before the cut; the engine's own order when omitted.

        Raises:
            NeurophicError: When the API refuses the call, or cannot be reached.
        """
        return self._call(_api.context(identifier=identifier, query=query, roles=roles, sources=sources, rerank=rerank))

    @overload
    def retrieve(
        self,
        identifier: str,
        query: str,
        *,
        goal: str | None = None,
        since: DateInput | None = None,
        until: DateInput | None = None,
        roles: Sequence[RoleInput] | None = None,
        limit: int | None = None,
        reference_date: DateInput | None = None,
        format: Literal["markdown"] = "markdown",
        sources: bool = False,
        rerank: RerankInput | None = None,
    ) -> str: ...

    @overload
    def retrieve(
        self,
        identifier: str,
        query: str,
        *,
        goal: str | None = None,
        since: DateInput | None = None,
        until: DateInput | None = None,
        roles: Sequence[RoleInput] | None = None,
        limit: int | None = None,
        reference_date: DateInput | None = None,
        format: Literal["json"],
        sources: bool = False,
        rerank: RerankInput | None = None,
    ) -> RetrieveResult: ...

    @overload
    def retrieve(
        self,
        identifier: str,
        query: str,
        *,
        goal: str | None = None,
        since: DateInput | None = None,
        until: DateInput | None = None,
        roles: Sequence[RoleInput] | None = None,
        limit: int | None = None,
        reference_date: DateInput | None = None,
        format: RetrieveFormat,
        sources: bool = False,
        rerank: RerankInput | None = None,
    ) -> str | RetrieveResult: ...

    def retrieve(
        self,
        identifier: str,
        query: str,
        *,
        goal: str | None = None,
        since: DateInput | None = None,
        until: DateInput | None = None,
        roles: Sequence[RoleInput] | None = None,
        limit: int | None = None,
        reference_date: DateInput | None = None,
        format: RetrieveFormat = "markdown",
        sources: bool = False,
        rerank: RerankInput | None = None,
    ) -> str | RetrieveResult:
        """Search memory. Markdown for a prompt by default, typed results with `format="json"`.

        Args:
            identifier: Your end-user id.
            query: What to search for, 1-2,000 characters.
            goal: Biases ranking towards memories relevant to it, up to 500 characters.
            since: Only memories observed at or after this time.
            until: Only memories observed at or before this time.
            roles: Whose words to return; the person's own when omitted.
            limit: Memories per requested role, 1-20. The API's default is 10.
            reference_date: The day relative time in the query, such as "last week", is read
                from. Now when omitted.
            format: `markdown` returns a string of sections ready for a prompt; `json` returns a
                `RetrieveResult` of memories, observations, patterns and sources.
            sources: Also return the original turns the memories were taken from, each once.
            rerank: A second ranking stage before the cut; the engine's own order when omitted.
                The limit still applies after it.

        Raises:
            ValueError: When `format` is neither `markdown` nor `json`.
            NeurophicError: When the API refuses the call, or cannot be reached.
        """
        return self._call(
            _api.retrieve(
                identifier=identifier,
                query=query,
                goal=goal,
                since=since,
                until=until,
                roles=roles,
                limit=limit,
                reference_date=reference_date,
                format=format,
                sources=sources,
                rerank=rerank,
            )
        )

    def close(self) -> None:
        """Release the connection pool. Does nothing to an `http_client` you passed in."""
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> Neurophic:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _call(self, request: _api.Request[T]) -> T:
        return request.read(self._send(request))

    def _send(self, request: _api.Request[Any]) -> httpx.Response:
        try:
            return self._http.request(
                request.method,
                self._base_url + request.path,
                json=request.json,
                params=request.params,
                headers=self._headers,
                timeout=self._timeout,
            )
        except httpx.TimeoutException as error:
            raise NeurophicTimeoutError(self._timeout) from error
        except httpx.RequestError as error:
            raise NeurophicConnectionError() from error


class MemoryResource:
    """`client.memory`: the stored records of an identifier, without ranking or search."""

    def __init__(self, client: Neurophic) -> None:
        self._client = client

    def list(self, identifier: str, *, page: int | None = None, per_page: int | None = None) -> MemoryList:
        """Every stored record, in pages, newest first.

        Args:
            identifier: Your end-user id.
            page: Starts at 1, the API's default.
            per_page: 1-50. The API's default is 20.

        Raises:
            NeurophicError: When the API refuses the call, or cannot be reached.
        """
        return self._client._call(_api.list_memories(identifier=identifier, page=page, per_page=per_page))

    def get(self, memory_id: str, *, identifier: str) -> MemorySummary:
        """One record by id: an observation, a memory, a decayed or superseded version, or a source turn.

        Args:
            memory_id: The memory to fetch.
            identifier: Your end-user id.

        Raises:
            ValueError: When `memory_id` is empty.
            NeurophicError: When there is no such memory for the identifier, or the API cannot be reached.
        """
        return self._client._call(_api.get_memory(memory_id=memory_id, identifier=identifier))

    def delete(self, memory_id: str, *, identifier: str, restore_previous: bool = False) -> None:
        """Remove a memory immediately and permanently.

        Args:
            memory_id: The memory to delete.
            identifier: Your end-user id.
            restore_previous: Delete only this version and restore the one it superseded, instead
                of removing the memory and every version it superseded.

        Raises:
            ValueError: When `memory_id` is empty.
            NeurophicError: When there is no such memory for the identifier, or the API cannot be reached.
        """
        self._client._call(
            _api.delete_memory(memory_id=memory_id, identifier=identifier, restore_previous=restore_previous)
        )


class AsyncNeurophic:
    """Async client for the Neurophic memory API. Same calls as `Neurophic`, awaited.

    Args:
        api_key: A project key. Falls back to the `NEUROPHIC_API_KEY` environment variable.
        base_url: Where requests go. Falls back to the `NEUROPHIC_BASE_URL` environment variable,
            then the production API.
        timeout: Seconds the client waits for each step of a request, an `httpx.Timeout`, or `None`
            for no limit. Defaults to 30 seconds, or to the timeout of an `http_client` you pass.
        http_client: Your own `httpx.AsyncClient`, for a proxy or event hooks. It keeps its own timeout
            unless you set `timeout`, and is yours to close. The client never retries; add your own
            backoff if you need it.

    Raises:
        ValueError: When no API key is given and `NEUROPHIC_API_KEY` is not set.

    Use it as an async context manager, or call `aclose()`, to release the connection pool.
    """

    memory: AsyncMemoryResource
    """List, get and delete stored memories."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | httpx.Timeout | NotGiven | None = NOT_GIVEN,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._headers = _api.headers(_resolve_api_key(api_key))
        self._base_url = _resolve_base_url(base_url)
        self._http = http_client if http_client is not None else httpx.AsyncClient(timeout=DEFAULT_TIMEOUT)
        self._owns_http = http_client is None
        self._timeout = self._http.timeout if isinstance(timeout, NotGiven) else httpx.Timeout(timeout)
        self.memory = AsyncMemoryResource(self)

    async def ingest(
        self,
        identifier: str,
        content: str,
        *,
        name: str | None = None,
        occurred_at: DateInput | None = None,
        role: RoleInput | None = None,
    ) -> IngestResult:
        """Store a memory. The write is queued and processed in the background.

        Args:
            identifier: Your end-user id, 1-500 characters.
            content: The text to remember, 1-10,000 characters.
            name: Display name for the identifier, 1-100 characters, no line breaks.
            occurred_at: When the content was said. Now when omitted; set it when backfilling
                history, oldest first.
            role: Who said it; the person when omitted. What the assistant says never replaces
                what the person said.

        Raises:
            NeurophicError: When the API refuses the write, or cannot be reached.
        """
        return await self._call(
            _api.ingest(identifier=identifier, content=content, name=name, occurred_at=occurred_at, role=role)
        )

    async def context(
        self,
        identifier: str,
        query: str,
        *,
        roles: Sequence[RoleInput] | None = None,
        sources: bool = False,
        rerank: RerankInput | None = None,
    ) -> str:
        """A short, prompt-ready block of the memories relevant to a query; empty when none are.

        Args:
            identifier: Your end-user id.
            query: What the user is asking about, 1-2,000 characters.
            roles: Whose words to include; the person's own when omitted.
            sources: Also include the original turns the memories were taken from, each once.
            rerank: A second ranking stage before the cut; the engine's own order when omitted.

        Raises:
            NeurophicError: When the API refuses the call, or cannot be reached.
        """
        return await self._call(
            _api.context(identifier=identifier, query=query, roles=roles, sources=sources, rerank=rerank)
        )

    @overload
    async def retrieve(
        self,
        identifier: str,
        query: str,
        *,
        goal: str | None = None,
        since: DateInput | None = None,
        until: DateInput | None = None,
        roles: Sequence[RoleInput] | None = None,
        limit: int | None = None,
        reference_date: DateInput | None = None,
        format: Literal["markdown"] = "markdown",
        sources: bool = False,
        rerank: RerankInput | None = None,
    ) -> str: ...

    @overload
    async def retrieve(
        self,
        identifier: str,
        query: str,
        *,
        goal: str | None = None,
        since: DateInput | None = None,
        until: DateInput | None = None,
        roles: Sequence[RoleInput] | None = None,
        limit: int | None = None,
        reference_date: DateInput | None = None,
        format: Literal["json"],
        sources: bool = False,
        rerank: RerankInput | None = None,
    ) -> RetrieveResult: ...

    @overload
    async def retrieve(
        self,
        identifier: str,
        query: str,
        *,
        goal: str | None = None,
        since: DateInput | None = None,
        until: DateInput | None = None,
        roles: Sequence[RoleInput] | None = None,
        limit: int | None = None,
        reference_date: DateInput | None = None,
        format: RetrieveFormat,
        sources: bool = False,
        rerank: RerankInput | None = None,
    ) -> str | RetrieveResult: ...

    async def retrieve(
        self,
        identifier: str,
        query: str,
        *,
        goal: str | None = None,
        since: DateInput | None = None,
        until: DateInput | None = None,
        roles: Sequence[RoleInput] | None = None,
        limit: int | None = None,
        reference_date: DateInput | None = None,
        format: RetrieveFormat = "markdown",
        sources: bool = False,
        rerank: RerankInput | None = None,
    ) -> str | RetrieveResult:
        """Search memory. Markdown for a prompt by default, typed results with `format="json"`.

        Args:
            identifier: Your end-user id.
            query: What to search for, 1-2,000 characters.
            goal: Biases ranking towards memories relevant to it, up to 500 characters.
            since: Only memories observed at or after this time.
            until: Only memories observed at or before this time.
            roles: Whose words to return; the person's own when omitted.
            limit: Memories per requested role, 1-20. The API's default is 10.
            reference_date: The day relative time in the query, such as "last week", is read
                from. Now when omitted.
            format: `markdown` returns a string of sections ready for a prompt; `json` returns a
                `RetrieveResult` of memories, observations, patterns and sources.
            sources: Also return the original turns the memories were taken from, each once.
            rerank: A second ranking stage before the cut; the engine's own order when omitted.
                The limit still applies after it.

        Raises:
            ValueError: When `format` is neither `markdown` nor `json`.
            NeurophicError: When the API refuses the call, or cannot be reached.
        """
        return await self._call(
            _api.retrieve(
                identifier=identifier,
                query=query,
                goal=goal,
                since=since,
                until=until,
                roles=roles,
                limit=limit,
                reference_date=reference_date,
                format=format,
                sources=sources,
                rerank=rerank,
            )
        )

    async def aclose(self) -> None:
        """Release the connection pool. Does nothing to an `http_client` you passed in."""
        if self._owns_http:
            await self._http.aclose()

    async def __aenter__(self) -> AsyncNeurophic:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def _call(self, request: _api.Request[T]) -> T:
        return request.read(await self._send(request))

    async def _send(self, request: _api.Request[Any]) -> httpx.Response:
        try:
            return await self._http.request(
                request.method,
                self._base_url + request.path,
                json=request.json,
                params=request.params,
                headers=self._headers,
                timeout=self._timeout,
            )
        except httpx.TimeoutException as error:
            raise NeurophicTimeoutError(self._timeout) from error
        except httpx.RequestError as error:
            raise NeurophicConnectionError() from error


class AsyncMemoryResource:
    """`client.memory`: the stored records of an identifier, without ranking or search."""

    def __init__(self, client: AsyncNeurophic) -> None:
        self._client = client

    async def list(self, identifier: str, *, page: int | None = None, per_page: int | None = None) -> MemoryList:
        """Every stored record, in pages, newest first.

        Args:
            identifier: Your end-user id.
            page: Starts at 1, the API's default.
            per_page: 1-50. The API's default is 20.

        Raises:
            NeurophicError: When the API refuses the call, or cannot be reached.
        """
        return await self._client._call(_api.list_memories(identifier=identifier, page=page, per_page=per_page))

    async def get(self, memory_id: str, *, identifier: str) -> MemorySummary:
        """One record by id: an observation, a memory, a decayed or superseded version, or a source turn.

        Args:
            memory_id: The memory to fetch.
            identifier: Your end-user id.

        Raises:
            ValueError: When `memory_id` is empty.
            NeurophicError: When there is no such memory for the identifier, or the API cannot be reached.
        """
        return await self._client._call(_api.get_memory(memory_id=memory_id, identifier=identifier))

    async def delete(self, memory_id: str, *, identifier: str, restore_previous: bool = False) -> None:
        """Remove a memory immediately and permanently.

        Args:
            memory_id: The memory to delete.
            identifier: Your end-user id.
            restore_previous: Delete only this version and restore the one it superseded, instead
                of removing the memory and every version it superseded.

        Raises:
            ValueError: When `memory_id` is empty.
            NeurophicError: When there is no such memory for the identifier, or the API cannot be reached.
        """
        await self._client._call(
            _api.delete_memory(memory_id=memory_id, identifier=identifier, restore_previous=restore_previous)
        )
