# neurophic-openai-agents

[![PyPI](https://img.shields.io/pypi/v/neurophic-openai-agents)](https://pypi.org/project/neurophic-openai-agents/)
[![Python](https://img.shields.io/pypi/pyversions/neurophic-openai-agents)](https://pypi.org/project/neurophic-openai-agents/)

Give an [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) agent long-term memory of each user with [Neurophic](https://neurophic.ai): two tools the model can call, and instructions with the relevant memories already in front of the model.

```bash
pip install neurophic-openai-agents
```

Python 3.10 or later, `openai-agents` 0.26 or later. The Agents SDK reads `OPENAI_API_KEY`; the client reads `NEUROPHIC_API_KEY`.

## Tools

```python
import asyncio

from agents import Agent, Runner
from neurophic import AsyncNeurophic
from neurophic_openai_agents import create_tools

client = AsyncNeurophic()  # reads NEUROPHIC_API_KEY
memory = create_tools(client, "user-123", name="Ada")

agent = Agent(
    name="Travel assistant",
    instructions="Use recall before answering and remember what the user shares.",
    tools=list(memory),
)


async def main() -> None:
    result = await Runner.run(agent, "Remember that I prefer window seats on long flights.")
    print(result.final_output)


asyncio.run(main())
```

`create_tools` returns `remember` and `recall`, scoped to the identifier you pass; the model never chooses whose memory it reads. `name` is the person's display name, shown in the console. `roles`, `sources` and `rerank` apply to every `recall` and are set by you. Both clients work: a sync `Neurophic` is called in a worker thread so the event loop is never blocked. `Runner.run_sync` works the same way.

`remember` is queued: the memory is processed in the background, so a `recall` in the same turn will not see it yet.

If a memory call fails, the model is told that memory is unavailable and the run carries on without it. If the model itself got the arguments wrong, it is told that instead, so it can correct the call.

## Instructions with memory

```python
from neurophic import Neurophic
from neurophic_openai_agents import with_context_sync

client = Neurophic()

instructions = with_context_sync(
    client,
    "user-123",
    "Can you find me a flight to Lisbon next month?",
    instructions="You are a travel assistant.",
)
```

For when you build the instructions yourself. `with_context` is the async form and takes either client; `with_context_sync` is for sync code with a sync `Neurophic`. Both return the instructions unchanged when nothing is relevant or the request fails. A `template`, a function `(context, instructions) -> str`, replaces the default layout.

## License

MIT
