# Neurophic Python SDK

[![PyPI](https://img.shields.io/pypi/v/neurophic)](https://pypi.org/project/neurophic/)
[![Python](https://img.shields.io/pypi/pyversions/neurophic)](https://pypi.org/project/neurophic/)
[![License](https://img.shields.io/pypi/l/neurophic)](https://github.com/neurophic/neurophic-sdk-python/blob/main/packages/neurophic/LICENSE)

Official Python client for the [Neurophic](https://neurophic.ai) memory API.

Neurophic is an adaptive memory layer for AI agents. Each of your users gets their own memory that learns and changes with them: send what they say, and get back what matters when your agent needs it.

## Installation

```bash
pip install neurophic
```

Requires Python 3.10+.

## Usage

```python
from neurophic import Neurophic

client = Neurophic(api_key="nph_xxx")  # or set NEUROPHIC_API_KEY

# Store what the user said. The write is queued and processed in the background.
client.ingest("user-123", "Loves hiking and photography")

# Before a model call, get a short block of relevant memories for the system prompt.
# An empty string when nothing is relevant.
context = client.context("user-123", "planning a weekend away")
```

### Storing memories

```python
# The receipt id becomes the memory id once the write is processed
receipt = client.ingest("user-123", "Loves hiking and photography")
print(receipt.id, receipt.status)  # 5f1d2c3e-... queued

# Backfill history: say when it was said, oldest first
client.ingest("user-123", "Moved to Bath last month", occurred_at="2026-03-14T10:30:00Z")

# Store what your agent said, so it can pick up where it left off
client.ingest("user-123", "Suggested the Cotswold Way for a first long hike", role="assistant")
```

### Searching memory

```python
# As Markdown, ready for a prompt
markdown = client.retrieve("user-123", "hobbies")

# Or as typed objects: memories, observations, patterns and the original turns, reranked before the cut
results = client.retrieve(
    "user-123",
    "what instruments do I play",
    format="json",
    roles=["user", "assistant"],
    sources=True,
    rerank="fast",
)

for memory in results.memories:
    print(memory.content)
    print(memory.role)         # user or assistant
    print(memory.occurred_at)  # datetime
    print(memory.relevance)    # None when rerank was used: the order is the ranking
    print(memory.source_id)    # id of the turn in results.sources

print(results.observations)  # recent writes not yet promoted to memories
print(results.patterns)      # summaries written from several memories, at most two
print(results.sources)       # the original turns, each once
```

Every date argument (`occurred_at`, `since`, `until`, `reference_date`) takes an ISO 8601 string, a `date` or a `datetime`. A naive `datetime` is sent as UTC, and times are sent to the millisecond. `MemoryRole` and `RerankMode` enums are available wherever a plain string is accepted.

Every result is a [pydantic](https://docs.pydantic.dev) model: `results.model_dump()` gives a dict and `results.model_dump_json()` JSON.

### Async

`AsyncNeurophic` has the same calls, awaited.

```python
from neurophic import AsyncNeurophic

async with AsyncNeurophic() as client:
    context = await client.context("user-123", "planning a weekend away")
```

### Managing memories

```python
memories = client.memory.list("user-123", page=1, per_page=20)
print(memories.total)

memory = client.memory.get(memories.memories[0].id, identifier="user-123")
print(memory.content)

# Remove the memory and every version it superseded
client.memory.delete(memory.id, identifier="user-123")

# Or delete only this version and restore the one it superseded
client.memory.delete(memory.id, identifier="user-123", restore_previous=True)
```

## Configuration

```python
client = Neurophic(
    api_key="nph_xxx",                    # Or set NEUROPHIC_API_KEY
    base_url="https://api.neurophic.ai",  # Or set NEUROPHIC_BASE_URL; default shown
    timeout=30,                           # Optional: seconds for each step of a request, an httpx.Timeout, or None
)
```

Pass your own `httpx.Client` (or `httpx.AsyncClient`) as `http_client` to add a proxy or event hooks. It keeps its own timeout unless you set `timeout`. The client never retries; add your own backoff if you need it.

Use the client as a context manager, or call `close()` (`aclose()` on the async client), to release its connections.

The installed version is `neurophic.__version__`.

## Error handling

Every HTTP and transport failure raises `neurophic.NeurophicError`. A response outside the 2xx range raises the subclass for its status, so you can catch what you expect by name and let the rest through:

| Status | Class |
|---|---|
| 400 | `BadRequestError`, with `details` on a validation error |
| 401 | `AuthenticationError` |
| 402 | `InsufficientCreditError`, with `balance` and `required` |
| 403 | `PermissionDeniedError` |
| 404 | `NotFoundError` |
| 409 | `MemoryLimitError` |
| 429 | `RateLimitError` |
| 5xx | `InternalServerError`, and `ServiceUnavailableError` for 503 |

Timeouts raise `NeurophicTimeoutError` and network failures `NeurophicConnectionError`; both have `status_code` `0`. A success response the client cannot read, not JSON or not the expected shape, raises `InvalidResponseError`, which usually means the API has changed and the client needs updating.

```python
from neurophic import BadRequestError, InsufficientCreditError, NeurophicError

try:
    client.ingest("user-123", "Prefers window seats")
except BadRequestError as error:
    for detail in error.details:
        print(f"{detail.field}: {detail.message}")
except InsufficientCreditError as error:
    print(f"Balance {error.balance}, required {error.required}. Top up the project.")
except NeurophicError as error:
    # status_code is the HTTP status, 0 for timeouts and connection failures;
    # code is the API error code, for example "PROJECT_SUSPENDED": branch on it, not on message
    print(error.status_code, error.code, error.message)
    print(error.body)  # the decoded error body, for anything not modelled above
```

## Documentation

Full reference at [neurophic.ai/docs/sdk/python](https://neurophic.ai/docs/sdk/python).

## Versioning

The package follows semantic versioning. Until 1.0, a minor version can change the API; every change is listed in the [changelog](https://github.com/neurophic/neurophic-sdk-python/blob/main/packages/neurophic/CHANGELOG.md).

## Development

From this package's folder in the [neurophic-sdk-python](https://github.com/neurophic/neurophic-sdk-python) repository:

```bash
uv sync
uv run ruff check && uv run ruff format --check
uv run mypy
uv run pytest
```

## License

MIT
