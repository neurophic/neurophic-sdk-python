"""Instructions with the relevant memories appended, for an agent you build yourself."""

from collections.abc import Callable, Sequence
from typing import TypeAlias

from neurophic import Neurophic, NeurophicError
from neurophic.types import RerankInput, RoleInput

from ._memory import Client, ClientAdapter

MAX_QUERY_LENGTH = 2000
"""The API accepts queries up to 2,000 characters; longer text is cut, not rejected."""

ContextTemplate: TypeAlias = Callable[[str, str | None], str]
"""Turns the context block and the instructions into the final instructions string."""


def default_template(context: str, instructions: str | None) -> str:
    """Append a `## Context from memory` section to the instructions, or return just that section."""
    block = f"## Context from memory\n{context}"
    return f"{instructions}\n\n{block}" if instructions else block


def _apply(template: ContextTemplate, context: str, instructions: str | None) -> str:
    if not context:
        return instructions or ""
    return template(context, instructions)


async def with_context(
    client: Client,
    identifier: str,
    query: str,
    *,
    instructions: str | None = None,
    template: ContextTemplate = default_template,
    roles: Sequence[RoleInput] | None = None,
    sources: bool = False,
    rerank: RerankInput | None = None,
) -> str:
    """The instructions with the memories relevant to `query` appended.

    Takes either client; a sync `Neurophic` is called in a worker thread. When nothing relevant is found,
    or the request fails, the instructions come back unchanged (or empty when there are none); nothing
    is raised. For sync code, see `with_context_sync`.

    Args:
        client: A `Neurophic` or `AsyncNeurophic` client.
        identifier: Whose memory to read.
        query: The text to fetch context for, usually the latest user message.
        instructions: Your own instructions for the model.
        template: Replaces `default_template` to lay the context out differently.
        roles: Whose words to include; the person's own when omitted.
        sources: Also include the original turns behind the memories.
        rerank: A second ranking stage, `"fast"` or `"thorough"`.
    """
    context = await _context(
        ClientAdapter(client), identifier=identifier, query=query, roles=roles, sources=sources, rerank=rerank
    )
    return _apply(template, context, instructions)


def with_context_sync(
    client: Neurophic,
    identifier: str,
    query: str,
    *,
    instructions: str | None = None,
    template: ContextTemplate = default_template,
    roles: Sequence[RoleInput] | None = None,
    sources: bool = False,
    rerank: RerankInput | None = None,
) -> str:
    """`with_context` for sync code, with a sync `Neurophic` client. Same arguments and behaviour."""
    if not isinstance(client, Neurophic):
        raise TypeError("with_context_sync takes a sync Neurophic client; use with_context with AsyncNeurophic")
    try:
        context = client.context(
            identifier=identifier, query=query[:MAX_QUERY_LENGTH], roles=roles, sources=sources, rerank=rerank
        )
    except NeurophicError:
        context = ""
    return _apply(template, context, instructions)


async def _context(
    memory: ClientAdapter,
    *,
    identifier: str,
    query: str,
    roles: Sequence[RoleInput] | None,
    sources: bool,
    rerank: RerankInput | None,
) -> str:
    """The context block for a query, or an empty string when there is none or the request fails."""
    try:
        return await memory.context(
            identifier=identifier, query=query[:MAX_QUERY_LENGTH], roles=roles, sources=sources, rerank=rerank
        )
    except NeurophicError:
        return ""
