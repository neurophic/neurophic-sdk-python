"""The remember and recall tools for an agent."""

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Annotated, Any

from agents import FunctionTool, RunContextWrapper, Tool, function_tool
from agents.exceptions import ModelBehaviorError
from pydantic import Field

from neurophic import ErrorCode, NeurophicError
from neurophic.types import RerankInput, RoleInput

from ._memory import Client, ClientAdapter

_UNAVAILABLE = "Memory is unavailable right now"


def _tool_error_message(_context: RunContextWrapper[Any], error: Exception) -> str:
    """What the model is told when a tool call fails, so the run carries on.

    Arguments the model got wrong are reported as such, so it can correct the call; anything else is
    reported as memory being unavailable.
    """
    if isinstance(error, ModelBehaviorError):
        return f"Invalid arguments: {error}"
    if isinstance(error, NeurophicError):
        if error.code == ErrorCode.VALIDATION_ERROR:
            details = "; ".join(f"{d.field}: {d.message}" for d in error.details or [])
            return f"Invalid arguments: {details or error}"
        return f"{_UNAVAILABLE}: {error}"
    return f"{_UNAVAILABLE}."


@dataclass(frozen=True)
class NeurophicTools:
    """The two memory tools for an agent. Iterable, so `tools=[*create_tools(...)]` works."""

    remember: FunctionTool
    recall: FunctionTool

    def __iter__(self) -> Iterator[Tool]:
        yield self.remember
        yield self.recall


def create_tools(
    client: Client,
    identifier: str,
    *,
    name: str | None = None,
    roles: Sequence[RoleInput] | None = None,
    sources: bool = False,
    rerank: RerankInput | None = None,
) -> NeurophicTools:
    """Build `remember` and `recall` tools scoped to one identifier.

    Args:
        client: A `Neurophic` or `AsyncNeurophic` client.
        identifier: Whose memory the tools read and write. Fixed here, never chosen by the model.
        name: Display name for the identifier, sent with every `remember`.
        roles: Whose words `recall` returns; the person's own when omitted.
        sources: Whether `recall` also returns the original turns behind the memories.
        rerank: A second ranking stage for `recall`, `"fast"` or `"thorough"`.
    """
    memory = ClientAdapter(client)

    @function_tool(failure_error_function=_tool_error_message)
    async def remember(content: Annotated[str, Field(min_length=1, max_length=10_000)]) -> str:
        """Store information in long-term memory. Writes are queued, not stored instantly.

        Args:
            content: The information to remember.
        """
        result = await memory.ingest(identifier=identifier, content=content, name=name)
        return json.dumps({"success": True, "id": result.id, "status": result.status})

    @function_tool(failure_error_function=_tool_error_message)
    async def recall(
        query: Annotated[str, Field(min_length=1, max_length=2000)],
        goal: Annotated[str | None, Field(max_length=500)] = None,
        since: str | None = None,
        until: str | None = None,
        limit: Annotated[int | None, Field(ge=1, le=20)] = None,
    ) -> str:
        """Search long-term memory for relevant information, returned as markdown.

        Args:
            query: What to search for.
            goal: Current goal or intent, to influence relevance ranking.
            since: ISO 8601 date; only return memories after this date.
            until: ISO 8601 date; only return memories before this date.
            limit: Maximum number of results per role, 1 to 20 (default 10).
        """
        return await memory.retrieve(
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

    return NeurophicTools(remember=remember, recall=recall)
