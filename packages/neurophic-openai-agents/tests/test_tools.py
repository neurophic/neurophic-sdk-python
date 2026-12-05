import json

import respx
from agents import Agent, RunConfig, Runner, Tool
from agents.items import ToolCallOutputItem
from agents.result import RunResult
from agents.testing import ScriptedModel, assistant_message, function_call
from httpx import Response

from neurophic import AsyncNeurophic, Neurophic
from neurophic_openai_agents import NeurophicTools, create_tools

from .conftest import fail, queue_ingest, sent_json, serve_retrieve


def tool_outputs(result: RunResult) -> list[str]:
    return [str(item.output) for item in result.new_items if isinstance(item, ToolCallOutputItem)]


def test_names_and_descriptions(client: Neurophic) -> None:
    tools = create_tools(client, "user-1")

    assert isinstance(tools, NeurophicTools)
    assert [tool.name for tool in (tools.remember, tools.recall)] == ["remember", "recall"]
    assert [type(tool).__name__ for tool in tools] == ["FunctionTool", "FunctionTool"]
    assert tools.remember.description.startswith("Store information in long-term memory")
    assert tools.recall.description.startswith("Search long-term memory")


def test_strict_schemas_keep_every_parameter_required(client: Neurophic) -> None:
    tools = create_tools(client, "user-1")

    for tool in (tools.remember, tools.recall):
        schema = tool.params_json_schema
        assert tool.strict_json_schema is True
        assert schema["additionalProperties"] is False
        assert sorted(schema["required"]) == sorted(schema["properties"])

    recall = tools.recall.params_json_schema["properties"]
    assert recall["query"]["type"] == "string"
    assert recall["query"]["description"] == "What to search for."
    for optional in ("goal", "since", "until", "limit"):
        assert {"type": "null"} in recall[optional]["anyOf"], optional
        assert recall[optional]["description"], optional


async def test_remember_ingests_under_the_identifier_and_name(
    api: respx.MockRouter, async_client: AsyncNeurophic
) -> None:
    ingest = queue_ingest(api)
    model = ScriptedModel(
        [
            [function_call("remember", {"content": "Prefers oat milk"}, call_id="call_1")],
            [assistant_message("Noted.")],
        ]
    )
    agent = Agent(name="Barista", model=model, tools=[*create_tools(async_client, "user-1", name="Ada")])

    result = await Runner.run(agent, "I prefer oat milk", run_config=RunConfig(tracing_disabled=True))

    assert result.final_output == "Noted."
    assert sent_json(ingest) == {"identifier": "user-1", "content": "Prefers oat milk", "name": "Ada"}
    assert json.loads(tool_outputs(result)[0]) == {"success": True, "id": "mem_1", "status": "queued"}


async def test_recall_searches_with_the_fixed_options(api: respx.MockRouter, async_client: AsyncNeurophic) -> None:
    retrieve = serve_retrieve(api)
    model = ScriptedModel(
        [
            [
                function_call(
                    "recall",
                    {"query": "coffee", "goal": "make breakfast", "since": None, "until": "2026-08-31", "limit": None},
                    call_id="call_1",
                )
            ],
            [assistant_message("Oat milk, as usual.")],
        ]
    )
    tools = create_tools(async_client, "user-1", roles=["user", "assistant"], sources=True, rerank="fast")
    agent = Agent(name="Barista", model=model, tools=[*tools])

    result = await Runner.run(agent, "My usual?", run_config=RunConfig(tracing_disabled=True))

    assert sent_json(retrieve) == {
        "identifier": "user-1",
        "query": "coffee",
        "goal": "make breakfast",
        "until": "2026-08-31",
        "roles": ["user", "assistant"],
        "sources": True,
        "rerank": "fast",
    }
    assert tool_outputs(result) == ["## Memories\n\nPrefers oat milk."]


async def test_a_sync_client_works_too(api: respx.MockRouter, client: Neurophic) -> None:
    ingest = queue_ingest(api)
    model = ScriptedModel(
        [[function_call("remember", {"content": "Prefers oat milk"}, call_id="call_1")], [assistant_message("Noted.")]]
    )
    agent = Agent(name="Barista", model=model, tools=[*create_tools(client, "user-1")])

    result = await Runner.run(agent, "I prefer oat milk", run_config=RunConfig(tracing_disabled=True))

    assert result.final_output == "Noted."
    assert sent_json(ingest) == {"identifier": "user-1", "content": "Prefers oat milk"}


async def test_a_failed_memory_call_is_reported_and_the_run_carries_on(
    api: respx.MockRouter, async_client: AsyncNeurophic
) -> None:
    fail(api, "/v1/retrieve")
    model = ScriptedModel(
        [
            [
                function_call(
                    "recall",
                    {"query": "coffee", "goal": None, "since": None, "until": None, "limit": None},
                    call_id="call_1",
                )
            ],
            [assistant_message("I can't check right now.")],
        ]
    )
    agent = Agent(name="Barista", model=model, tools=[*create_tools(async_client, "user-1")])

    result = await Runner.run(agent, "My usual?", run_config=RunConfig(tracing_disabled=True))

    assert result.final_output == "I can't check right now."
    assert tool_outputs(result) == ["Memory is unavailable right now: Try again later"]


async def test_the_models_own_bad_arguments_are_reported_as_such(
    api: respx.MockRouter, async_client: AsyncNeurophic
) -> None:
    retrieve = serve_retrieve(api)
    model = ScriptedModel(
        [
            [
                function_call(
                    "recall",
                    {"query": "coffee", "goal": None, "since": None, "until": None, "limit": "ten"},
                    call_id="call_1",
                )
            ],
            [assistant_message("Let me try again.")],
        ]
    )
    agent = Agent(name="Barista", model=model, tools=[*create_tools(async_client, "user-1")])

    result = await Runner.run(agent, "My usual?", run_config=RunConfig(tracing_disabled=True))

    assert tool_outputs(result)[0].startswith("Invalid arguments: ")
    assert not retrieve.called


async def test_out_of_range_arguments_never_reach_the_api(api: respx.MockRouter, async_client: AsyncNeurophic) -> None:
    retrieve = serve_retrieve(api)
    model = ScriptedModel(
        [
            [
                function_call(
                    "recall",
                    {"query": "coffee", "goal": None, "since": None, "until": None, "limit": 50},
                    call_id="call_1",
                )
            ],
            [assistant_message("Let me try again.")],
        ]
    )
    agent = Agent(name="Barista", model=model, tools=[*create_tools(async_client, "user-1")])

    result = await Runner.run(agent, "My usual?", run_config=RunConfig(tracing_disabled=True))

    assert tool_outputs(result)[0].startswith("Invalid arguments: ")
    assert not retrieve.called


def test_schemas_carry_the_api_limits(client: Neurophic) -> None:
    tools = create_tools(client, "user-1")
    recall = tools.recall.params_json_schema["properties"]
    remember = tools.remember.params_json_schema["properties"]

    assert (recall["query"]["minLength"], recall["query"]["maxLength"]) == (1, 2000)
    assert next(v for v in recall["goal"]["anyOf"] if v.get("type") == "string")["maxLength"] == 500
    assert next(v for v in recall["limit"]["anyOf"] if v.get("type") == "integer") == {
        "type": "integer",
        "minimum": 1,
        "maximum": 20,
    }
    assert (remember["content"]["minLength"], remember["content"]["maxLength"]) == (1, 10_000)


async def test_a_validation_error_from_the_api_is_reported_as_bad_arguments(
    api: respx.MockRouter, async_client: AsyncNeurophic
) -> None:
    api.post("/v1/retrieve").mock(
        return_value=Response(
            400,
            json={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Invalid request",
                    "details": [{"field": "since", "message": "Must be a date."}],
                }
            },
        )
    )
    model = ScriptedModel(
        [
            [
                function_call(
                    "recall",
                    {"query": "coffee", "goal": None, "since": "yesterday", "until": None, "limit": None},
                    call_id="call_1",
                )
            ],
            [assistant_message("Let me try again.")],
        ]
    )
    agent = Agent(name="Barista", model=model, tools=[*create_tools(async_client, "user-1")])

    result = await Runner.run(agent, "My usual?", run_config=RunConfig(tracing_disabled=True))

    assert tool_outputs(result) == ["Invalid arguments: since: Must be a date."]


async def test_a_failed_remember_is_reported_too(api: respx.MockRouter, async_client: AsyncNeurophic) -> None:
    fail(api, "/v1/ingest")
    model = ScriptedModel(
        [
            [function_call("remember", {"content": "Prefers oat milk"}, call_id="call_1")],
            [assistant_message("Noted anyway.")],
        ]
    )
    agent = Agent(name="Barista", model=model, tools=[*create_tools(async_client, "user-1")])

    result = await Runner.run(agent, "I prefer oat milk", run_config=RunConfig(tracing_disabled=True))

    assert tool_outputs(result) == ["Memory is unavailable right now: Try again later"]


async def test_an_unexpected_error_is_reported_without_detail(
    api: respx.MockRouter, async_client: AsyncNeurophic
) -> None:
    api.post("/v1/ingest").mock(side_effect=RuntimeError("boom"))
    model = ScriptedModel(
        [
            [function_call("remember", {"content": "Prefers oat milk"}, call_id="call_1")],
            [assistant_message("Noted anyway.")],
        ]
    )
    agent = Agent(name="Barista", model=model, tools=[*create_tools(async_client, "user-1")])

    result = await Runner.run(agent, "I prefer oat milk", run_config=RunConfig(tracing_disabled=True))

    assert tool_outputs(result) == ["Memory is unavailable right now."]


async def test_a_sync_client_recalls_with_every_option(api: respx.MockRouter, client: Neurophic) -> None:
    retrieve = serve_retrieve(api)
    model = ScriptedModel(
        [
            [
                function_call(
                    "recall",
                    {"query": "coffee", "goal": None, "since": "2026-01-01", "until": None, "limit": 5},
                    call_id="call_1",
                )
            ],
            [assistant_message("Oat milk.")],
        ]
    )
    agent = Agent(name="Barista", model=model, tools=list(create_tools(client, "user-1", rerank="thorough")))

    await Runner.run(agent, "My usual?", run_config=RunConfig(tracing_disabled=True))

    assert sent_json(retrieve) == {
        "identifier": "user-1",
        "query": "coffee",
        "since": "2026-01-01",
        "limit": 5,
        "rerank": "thorough",
    }


def test_the_tools_type_as_a_tool_list(client: Neurophic) -> None:
    tools: list[Tool] = list(create_tools(client, "user-1"))

    assert len(tools) == 2
