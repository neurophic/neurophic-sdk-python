# Changelog

## 0.1.0 - 2026-12-04

The first release: a typed client for every endpoint of the Neurophic memory API.

### Added

- `Neurophic` and `AsyncNeurophic` clients with `ingest()`, `context()` and `retrieve()`; the API key falls back to `NEUROPHIC_API_KEY`.
- `retrieve()` returns Markdown ready for a prompt, or typed results with `format="json"`.
- `client.memory.list()`, `get()` and `delete()`, with `restore_previous` on delete.
- `MemoryRole` and `RerankMode` enums, with plain strings accepted too; dates as ISO 8601 strings, `date` or `datetime`.
- `NeurophicError` with the API's `status_code` and `code`, raised as a subclass per status such as `AuthenticationError` and `NotFoundError`; `NeurophicTimeoutError` and `NeurophicConnectionError` for transport failures.
- Python 3.10 or later, on httpx and pydantic.
