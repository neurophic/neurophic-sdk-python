"""Exceptions.

Every failure raises `NeurophicError`. A response outside the 2xx range raises the subclass for its
status, so `except NotFoundError` works, and carries the API's `code` for the cases a status cannot
tell apart. Branch on `code`, never on `message`.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from .types import _StrEnum


class ErrorCode(_StrEnum):
    """Every code `NeurophicError.code` can hold, to compare against.

    The API's documented codes first, then the four the client sets itself. The code stays a
    plain string, so one this version does not know still parses.
    """

    VALIDATION_ERROR = "VALIDATION_ERROR"
    BAD_REQUEST = "BAD_REQUEST"
    UNAUTHORIZED = "UNAUTHORIZED"
    INSUFFICIENT_CREDIT = "INSUFFICIENT_CREDIT"
    PROJECT_SUSPENDED = "PROJECT_SUSPENDED"
    NOT_FOUND = "NOT_FOUND"
    MEMORY_LIMIT_REACHED = "MEMORY_LIMIT_REACHED"
    SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"
    INTERNAL_ERROR = "INTERNAL_ERROR"

    TIMEOUT = "TIMEOUT"
    """The client stopped waiting; see `NeurophicTimeoutError`."""
    CONNECTION_ERROR = "CONNECTION_ERROR"
    """The request did not complete; see `NeurophicConnectionError`."""
    INVALID_RESPONSE = "INVALID_RESPONSE"
    """A success status with a body the client could not read; see `InvalidResponseError`."""
    UNKNOWN = "UNKNOWN"
    """An error response without the standard envelope, for example a plain-text 413 from the edge."""


@dataclass(frozen=True, slots=True)
class ValidationDetail:
    """One field-level problem on a `VALIDATION_ERROR`."""

    field: str
    message: str


class NeurophicError(Exception):
    """Base of every error the client raises.

    Attributes:
        message: The API's message.
        status_code: The HTTP status; 0 for timeouts and connection failures.
        code: The API error code, for example `INSUFFICIENT_CREDIT`, comparable to `ErrorCode`;
            `UNKNOWN` when the body is not the standard envelope, for example a `413` from the
            edge.
        details: The field-level problems on a `VALIDATION_ERROR`.
        body: The decoded response body, for anything not modelled above.
        retry_after: Seconds to wait, from the `Retry-After` header when the API sent one.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        code: str,
        details: Sequence[ValidationDetail] = (),
        body: Any = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.details = list(details)
        self.body = body
        self.retry_after = retry_after

    def __repr__(self) -> str:
        return f"{type(self).__name__}(status_code={self.status_code}, code={self.code!r}, message={self.message!r})"

    def __reduce__(self) -> tuple[Any, ...]:
        # Rebuild without calling __init__, so every subclass pickles and copies whatever its signature
        return (_restore, (type(self), self.message, dict(self.__dict__)))


class BadRequestError(NeurophicError):
    """400: `VALIDATION_ERROR`, with the fields in `details`, or `BAD_REQUEST` when the body is not JSON."""


class AuthenticationError(NeurophicError):
    """401 `UNAUTHORIZED`: the key is missing, malformed, revoked or expired."""


class InsufficientCreditError(NeurophicError):
    """402 `INSUFFICIENT_CREDIT`: the project cannot pay for the call. `balance` and `required` are in GBP."""

    @property
    def balance(self) -> float | None:
        """The project's current credit."""
        return _number(self.body, "balance")

    @property
    def required(self) -> float | None:
        """The balance needed before the call is accepted."""
        return _number(self.body, "required")


class PermissionDeniedError(NeurophicError):
    """403: `PROJECT_SUSPENDED`, or a block at the edge before the request reached the API."""


class NotFoundError(NeurophicError):
    """404 `NOT_FOUND`: no such route, or no memory with that id for this identifier."""


class MemoryLimitError(NeurophicError):
    """409 `MEMORY_LIMIT_REACHED`: the identifier is at the project's stored-memory cap."""


class RateLimitError(NeurophicError):
    """429: too many requests, from the edge. `retry_after` says how long to wait when it was sent."""


class InternalServerError(NeurophicError):
    """5xx: `INTERNAL_ERROR`, or any other failure on the API's side."""


class ServiceUnavailableError(InternalServerError):
    """503 `SERVICE_UNAVAILABLE`: the platform is in maintenance. Retry shortly."""


class NeurophicTimeoutError(NeurophicError):
    """The client stopped waiting. The API may still have handled the request. `timeout` is the limit that applied."""

    def __init__(self, timeout: httpx.Timeout) -> None:
        phases = {timeout.connect, timeout.read, timeout.write, timeout.pool}
        seconds = phases.pop() if len(phases) == 1 else None
        after = f" after {seconds:g} second{'' if seconds == 1 else 's'}" if seconds is not None else ""
        super().__init__(f"Request timed out{after}.", status_code=0, code="TIMEOUT")
        self.timeout = timeout


class NeurophicConnectionError(NeurophicError):
    """The request did not complete: the API could not be reached, or the reply could not be read.

    The API may still have handled the request. The underlying httpx error is `__cause__`.
    """

    def __init__(self) -> None:
        super().__init__("Failed to connect to the Neurophic API.", status_code=0, code="CONNECTION_ERROR")


class InvalidResponseError(NeurophicError):
    """A success status with a body this version cannot read: not JSON, or not the expected shape.

    The underlying error is `__cause__`. It usually means the API has changed and the client needs updating.
    """

    def __init__(self, message: str, *, status_code: int, body: Any = None) -> None:
        super().__init__(message, status_code=status_code, code="INVALID_RESPONSE", body=body)


def error_from_response(response: httpx.Response) -> NeurophicError:
    """The error for a response outside the 2xx range: the subclass for its status, filled from the body."""
    status_code = response.status_code
    error_class = _class_for(status_code)
    retry_after = _retry_after(response.headers.get("Retry-After"))
    text = response.text

    if 300 <= status_code < 400:
        location = response.headers.get("Location")
        where = f"to {location}" if location else f"with HTTP {status_code}"
        message = f"Redirected {where}. The API never redirects; check base_url."
        return error_class(message, status_code=status_code, code="UNKNOWN", body=text or None, retry_after=retry_after)

    decoded: Any = None
    if text:
        with contextlib.suppress(ValueError):
            decoded = json.loads(text)

    envelope = _envelope(decoded)
    if envelope is not None:
        message, code, details = envelope
        return error_class(
            message, status_code=status_code, code=code, details=details, body=decoded, retry_after=retry_after
        )

    if text:
        body = decoded if decoded is not None else text
        return error_class(text[:200], status_code=status_code, code="UNKNOWN", body=body, retry_after=retry_after)

    return error_class(f"HTTP {status_code} error", status_code=status_code, code="UNKNOWN", retry_after=retry_after)


_BY_STATUS: dict[int, type[NeurophicError]] = {
    400: BadRequestError,
    401: AuthenticationError,
    402: InsufficientCreditError,
    403: PermissionDeniedError,
    404: NotFoundError,
    409: MemoryLimitError,
    429: RateLimitError,
    503: ServiceUnavailableError,
}


def _class_for(status_code: int) -> type[NeurophicError]:
    if status_code in _BY_STATUS:
        return _BY_STATUS[status_code]
    if status_code >= 500:
        return InternalServerError
    return NeurophicError


def _envelope(decoded: Any) -> tuple[str, str, list[ValidationDetail]] | None:
    """The message, code and details of an error body, or None when the body is not one.

    The API sends `{"error": {"code", "message", "details"}}`; the edge in front of it sends
    `{"error": "text"}` for an oversized body.
    """
    error = decoded.get("error") if isinstance(decoded, dict) else None
    if isinstance(error, str):
        return error, "UNKNOWN", []
    if not isinstance(error, dict):
        return None
    message, code = error.get("message"), error.get("code")
    if not isinstance(message, str) or not isinstance(code, str):
        return None
    raw_details = error.get("details")
    details = [
        ValidationDetail(detail["field"], detail["message"])
        for detail in (raw_details if isinstance(raw_details, list) else [])
        if isinstance(detail, dict) and isinstance(detail.get("field"), str) and isinstance(detail.get("message"), str)
    ]
    return message, code, details


def _number(body: Any, key: str) -> float | None:
    error = body.get("error") if isinstance(body, dict) else None
    value = error.get(key) if isinstance(error, dict) else None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _restore(cls: type[NeurophicError], message: str, state: dict[str, Any]) -> NeurophicError:
    error = Exception.__new__(cls)
    Exception.__init__(error, message)
    error.__dict__.update(state)
    return error


def _retry_after(header: str | None) -> float | None:
    """Seconds from a `Retry-After` header, given as whole seconds or an HTTP-date; None for anything else."""
    if header is None:
        return None
    seconds = header.strip()
    if seconds.isascii() and seconds.isdigit():
        return float(seconds)
    try:
        when = parsedate_to_datetime(header)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max((when - datetime.now(timezone.utc)).total_seconds(), 0.0)
