import pytest
import respx

from neurophic import AsyncNeurophic, Neurophic
from neurophic_openai_agents import MAX_QUERY_LENGTH, default_template, with_context, with_context_sync

from .conftest import fail, sent_json, serve_context


def test_default_template() -> None:
    assert default_template("- A", "Base") == "Base\n\n## Context from memory\n- A"
    assert default_template("- A", None) == "## Context from memory\n- A"


def test_appends_the_context_block(api: respx.MockRouter, client: Neurophic) -> None:
    context = serve_context(api)

    instructions = with_context_sync(client, "user-1", "coffee", instructions="You are a barista.", sources=True)

    assert instructions == "You are a barista.\n\n## Context from memory\n- Prefers oat milk. (memory)"
    assert sent_json(context) == {"identifier": "user-1", "query": "coffee", "sources": True}


def test_returns_the_block_alone_without_instructions(api: respx.MockRouter, client: Neurophic) -> None:
    serve_context(api)

    assert with_context_sync(client, "user-1", "coffee") == "## Context from memory\n- Prefers oat milk. (memory)"


def test_returns_instructions_unchanged_when_nothing_is_relevant(api: respx.MockRouter, client: Neurophic) -> None:
    serve_context(api, "")

    assert with_context_sync(client, "user-1", "coffee", instructions="Base") == "Base"
    assert with_context_sync(client, "user-1", "coffee") == ""


def test_returns_instructions_unchanged_when_memory_fails(api: respx.MockRouter, client: Neurophic) -> None:
    fail(api, "/v1/context")

    assert with_context_sync(client, "user-1", "coffee", instructions="Base") == "Base"
    assert with_context_sync(client, "user-1", "coffee") == ""


def test_custom_template(api: respx.MockRouter, client: Neurophic) -> None:
    serve_context(api)

    instructions = with_context_sync(
        client,
        "user-1",
        "coffee",
        instructions="Base",
        template=lambda context, base: f"{base}\n<memory>{context}</memory>",
    )

    assert instructions == "Base\n<memory>- Prefers oat milk. (memory)</memory>"


async def test_async_client(api: respx.MockRouter, async_client: AsyncNeurophic) -> None:
    context = serve_context(api)

    instructions = await with_context(async_client, "user-1", "coffee", instructions="Base", roles=["assistant"])

    assert instructions == "Base\n\n## Context from memory\n- Prefers oat milk. (memory)"
    assert sent_json(context) == {"identifier": "user-1", "query": "coffee", "roles": ["assistant"]}


async def test_async_client_swallows_memory_failures(api: respx.MockRouter, async_client: AsyncNeurophic) -> None:
    fail(api, "/v1/context")

    assert await with_context(async_client, "user-1", "coffee", instructions="Base") == "Base"


async def test_a_sync_client_works_in_async_code(api: respx.MockRouter, client: Neurophic) -> None:
    serve_context(api)

    assert await with_context(client, "user-1", "coffee", instructions="Base") == (
        "Base\n\n## Context from memory\n- Prefers oat milk. (memory)"
    )


async def test_a_long_query_is_cut_to_the_limit(
    api: respx.MockRouter, async_client: AsyncNeurophic, client: Neurophic
) -> None:
    context = serve_context(api)

    await with_context(async_client, "user-1", "x" * (MAX_QUERY_LENGTH + 5))
    assert len(sent_json(context)["query"]) == MAX_QUERY_LENGTH
    with_context_sync(client, "user-1", "y" * (MAX_QUERY_LENGTH + 5))
    assert len(sent_json(context)["query"]) == MAX_QUERY_LENGTH


def test_the_sync_form_refuses_an_async_client(async_client: AsyncNeurophic) -> None:
    with pytest.raises(TypeError, match="with_context"):
        with_context_sync(async_client, "user-1", "coffee")  # type: ignore[arg-type]
