"""Shared fixtures' building blocks: canned bodies, the fake routes every file uses, and request readers."""

from __future__ import annotations

import json
from typing import Any

import httpx
import respx

BASE_URL = "https://api.neurophic.ai"

MEMORY: dict[str, Any] = {
    "id": "mem_1",
    "content": "Prefers oat milk",
    "phase": "long_term",
    "createdAt": "2026-09-01T10:00:00.000Z",
}

STRUCTURED_RESULT: dict[str, Any] = {
    "memories": [
        {
            "id": "mem_1",
            "content": "Prefers oat milk",
            "claimType": "semantic",
            "relevance": 0.91,
            "causedBy": ["Became lactose intolerant"],
            "leadTo": [],
            "createdAt": "2026-09-01T10:00:00.000Z",
            "occurredAt": "2026-08-30T08:15:00.000Z",
            "eventDate": None,
            "role": "user",
            "sourceId": "src_1",
        },
        {
            "id": "mem_2",
            "content": "Recommended the cafe on Walcot Street",
            "claimType": "episodic",
            "relevance": 0.74,
            "causedBy": [],
            "leadTo": [],
            "createdAt": "2026-09-02T10:00:00.000Z",
            "occurredAt": "2026-09-02T09:00:00.000Z",
            "eventDate": "2026-09-05",
            "role": "assistant",
        },
    ],
    "observations": [
        {
            "id": "obs_1",
            "content": "Mentioned a new job",
            "relevance": 0.5,
            "createdAt": "2026-09-03T10:00:00.000Z",
            "occurredAt": "2026-09-03T10:00:00.000Z",
            "role": "user",
        }
    ],
    "patterns": [
        {
            "content": "Orders coffee before 9am on work days",
            "claimType": "semantic",
            "confidence": 0.7,
            "relevance": 0.6,
            "createdAt": "2026-09-02T10:00:00.000Z",
            "updatedAt": "2026-09-04T10:00:00.000Z",
        }
    ],
    "sources": [
        {
            "id": "src_1",
            "role": "user",
            "content": "Oat milk for me, always.",
            "occurredAt": "2026-08-30T08:15:00.000Z",
        }
    ],
}


def json_response(status_code: int, body: Any) -> httpx.Response:
    return httpx.Response(status_code, json=body)


def envelope(code: str, message: str = "Failed", **extra: Any) -> dict[str, Any]:
    """The API's error body."""
    return {"error": {"code": code, "message": message, **extra}}


def queued_ingest(api: respx.MockRouter) -> respx.Route:
    """The ingest endpoint answering with a receipt."""
    return api.post("/v1/ingest").mock(return_value=json_response(202, {"id": "mem_1", "status": "queued"}))


def last_request(route: respx.Route) -> httpx.Request:
    return route.calls.last.request


def sent_json(route: respx.Route) -> Any:
    return json.loads(last_request(route).content)


def sent_timeout(route: respx.Route) -> dict[str, float | None]:
    timeout: dict[str, float | None] = last_request(route).extensions["timeout"]
    return timeout
