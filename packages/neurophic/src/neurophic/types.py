"""Result types and enums. Every value the API returns is read by its camelCase name and exposed in snake_case."""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

__all__ = [
    "DateInput",
    "IngestResult",
    "MemoryList",
    "MemoryRole",
    "MemorySummary",
    "RerankInput",
    "RerankMode",
    "RetrieveFormat",
    "RetrieveResult",
    "RetrievedMemory",
    "RetrievedObservation",
    "RetrievedPattern",
    "RetrievedSource",
    "RoleInput",
]


class _StrEnum(str, Enum):
    """An enum that is also its string value, so `str()` and f-strings print the value on every Python."""

    def __str__(self) -> str:
        return str(self.value)


class MemoryRole(_StrEnum):
    """Who said a piece of content: the person the identifier represents, or your agent."""

    USER = "user"
    ASSISTANT = "assistant"


class RerankMode(_StrEnum):
    """The second ranking stage before the cut. `NONE` keeps the engine's own order."""

    NONE = "none"
    FAST = "fast"
    THOROUGH = "thorough"


RetrieveFormat = Literal["markdown", "json"]
"""The shape `retrieve` returns: Markdown for a prompt, or JSON as typed results."""

DateInput = str | date | datetime
"""A date argument: ISO 8601 text, a date, or a datetime. A naive datetime is sent as UTC."""

RoleInput = MemoryRole | Literal["user", "assistant"]
"""A role argument: the enum, or its plain value."""

RerankInput = RerankMode | Literal["none", "fast", "thorough"]
"""A rerank argument: the enum, or its plain value."""

_Role = Annotated[MemoryRole | str, Field(union_mode="left_to_right")]
"""A `MemoryRole`, or plain text for a role this version of the client does not know."""


class _Result(BaseModel):
    """Immutable, read by the API's camelCase names, and open to fields added later."""

    model_config = ConfigDict(alias_generator=to_camel, validate_by_name=True, frozen=True, extra="allow")


class IngestResult(_Result):
    id: str
    """Becomes the memory id once the write is processed."""
    status: str
    """`queued`: the write is stored and processed in the background."""


class MemorySummary(_Result):
    id: str
    content: str
    phase: str
    """`short_term` until processing promotes the write, then `long_term`; `decayed` or `source` later."""
    created_at: datetime


class MemoryList(_Result):
    memories: list[MemorySummary]
    page: int
    per_page: int
    total: int
    """Every record for the identifier, including decayed and superseded versions."""


class RetrievedMemory(_Result):
    id: str
    content: str
    claim_type: str
    relevance: float | None = None
    """None when rerank was used; the order of the list is then the ranking."""
    caused_by: list[str] = Field(default_factory=list)
    lead_to: list[str] = Field(default_factory=list)
    created_at: datetime
    """When the memory was promoted."""
    occurred_at: datetime
    """When the content was said or observed."""
    event_date: date | None = None
    """The day a memory about a dated event refers to."""
    role: _Role
    source_id: str | None = None
    """Id of the turn in the result's sources this memory was taken from; set when sources were requested."""


class RetrievedObservation(_Result):
    id: str
    content: str
    relevance: float | None = None
    """None when rerank was used."""
    created_at: datetime
    occurred_at: datetime
    role: _Role


class RetrievedPattern(_Result):
    content: str
    claim_type: str
    confidence: float
    relevance: float | None = None
    """None when rerank was used."""
    created_at: datetime
    updated_at: datetime
    """When the pattern's text last changed."""


class RetrievedSource(_Result):
    id: str
    role: _Role
    content: str
    occurred_at: datetime


class RetrieveResult(_Result):
    memories: list[RetrievedMemory] = Field(default_factory=list)
    """The person's memories first, then the assistant's when asked for, each in ranked order."""
    observations: list[RetrievedObservation] = Field(default_factory=list)
    patterns: list[RetrievedPattern] = Field(default_factory=list)
    """At most two, in ranked order."""
    sources: list[RetrievedSource] = Field(default_factory=list)
    """The original turns behind the memories, each once; empty unless sources was requested."""
