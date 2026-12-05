"""One async surface over the sync and async Neurophic clients.

The Agents SDK runs tools on the event loop, so a sync client is called in a worker thread
rather than blocking the loop.
"""

import asyncio
from collections.abc import Sequence
from typing import TypeAlias

from neurophic import AsyncNeurophic, IngestResult, Neurophic
from neurophic.types import RerankInput, RoleInput

Client: TypeAlias = Neurophic | AsyncNeurophic


class ClientAdapter:
    def __init__(self, client: Client) -> None:
        self._client = client

    async def ingest(self, *, identifier: str, content: str, name: str | None) -> IngestResult:
        if isinstance(self._client, AsyncNeurophic):
            return await self._client.ingest(identifier=identifier, content=content, name=name)
        return await asyncio.to_thread(self._client.ingest, identifier=identifier, content=content, name=name)

    async def retrieve(
        self,
        *,
        identifier: str,
        query: str,
        goal: str | None,
        since: str | None,
        until: str | None,
        limit: int | None,
        roles: Sequence[RoleInput] | None,
        sources: bool,
        rerank: RerankInput | None,
    ) -> str:
        if isinstance(self._client, AsyncNeurophic):
            return await self._client.retrieve(
                identifier=identifier,
                query=query,
                goal=goal,
                since=since,
                until=until,
                limit=limit,
                roles=roles,
                sources=sources,
                rerank=rerank,
            )
        return await asyncio.to_thread(
            self._client.retrieve,
            identifier=identifier,
            query=query,
            goal=goal,
            since=since,
            until=until,
            limit=limit,
            roles=roles,
            sources=sources,
            rerank=rerank,
        )

    async def context(
        self,
        *,
        identifier: str,
        query: str,
        roles: Sequence[RoleInput] | None,
        sources: bool,
        rerank: RerankInput | None,
    ) -> str:
        if isinstance(self._client, AsyncNeurophic):
            return await self._client.context(
                identifier=identifier, query=query, roles=roles, sources=sources, rerank=rerank
            )
        return await asyncio.to_thread(
            self._client.context, identifier=identifier, query=query, roles=roles, sources=sources, rerank=rerank
        )
