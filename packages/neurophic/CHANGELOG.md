# Changelog

## 0.1.0 - 2026-12-02

The first release: a typed client for every endpoint of the Neurophic memory API.

### Added

- `Neurophic` and `AsyncNeurophic` clients with `ingest()`, `context()` and `retrieve()`; the API key falls back to `NEUROPHIC_API_KEY` and the base URL to `NEUROPHIC_BASE_URL`.
- `retrieve()` returns Markdown ready for a prompt by default, and typed results with `format="json"` (`RetrieveResult` of `RetrievedMemory`, `RetrievedObservation`, `RetrievedPattern` and `RetrievedSource`).
- `client.memory.list()`, `get()` and `delete()`, with `restore_previous` on delete.
- `MemoryRole` and `RerankMode` enums, with plain strings accepted everywhere an enum is; dates accepted as ISO 8601 strings, `date` or `datetime`.
- `NeurophicError` with the API's `status_code`, error code (a string, comparable to the `ErrorCode` constants), `ValidationDetail` list, decoded body and `retry_after`, raised as the subclass for the status: `BadRequestError`, `AuthenticationError`, `InsufficientCreditError` (with `balance` and `required`), `PermissionDeniedError`, `NotFoundError`, `MemoryLimitError`, `RateLimitError`, `InternalServerError` and `ServiceUnavailableError`. `NeurophicTimeoutError` and `NeurophicConnectionError` for transport failures; `InvalidResponseError` for a success response the client cannot read.
- Python 3.10 or later, on httpx and pydantic. `timeout` takes seconds, an `httpx.Timeout` or `None`; pass your own `httpx.Client` to add a proxy or event hooks, and it keeps its own timeout. The client never retries.
