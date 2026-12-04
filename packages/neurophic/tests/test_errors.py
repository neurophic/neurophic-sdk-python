"""How failures surface: the status subclasses, the envelope, transport errors and unreadable bodies."""

from __future__ import annotations

import copy
import pickle

import httpx
import pytest
import respx

from neurophic import (
    AuthenticationError,
    BadRequestError,
    ErrorCode,
    InsufficientCreditError,
    InternalServerError,
    InvalidResponseError,
    MemoryLimitError,
    Neurophic,
    NeurophicConnectionError,
    NeurophicError,
    NeurophicTimeoutError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    ServiceUnavailableError,
)
from neurophic.errors import error_from_response
from tests.helpers import envelope, json_response


def test_parses_the_standard_error_envelope(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/context").mock(return_value=json_response(401, envelope("UNAUTHORIZED", "Invalid API key")))

    with pytest.raises(AuthenticationError) as raised:
        client.context("user-1", "query")

    error = raised.value
    assert error.status_code == 401
    assert error.code == "UNAUTHORIZED"
    assert error.code == ErrorCode.UNAUTHORIZED
    assert error.message == "Invalid API key"
    assert str(error) == "Invalid API key"
    assert repr(error) == "AuthenticationError(status_code=401, code='UNAUTHORIZED', message='Invalid API key')"
    assert error.details == []
    assert error.retry_after is None


def test_parses_validation_details(api: respx.MockRouter, client: Neurophic) -> None:
    details = [{"field": "content", "message": "Content cannot be empty."}]
    api.post("/v1/ingest").mock(
        return_value=json_response(400, envelope("VALIDATION_ERROR", "Invalid request", details=details))
    )

    with pytest.raises(BadRequestError) as raised:
        client.ingest("user-1", "")

    assert raised.value.code == ErrorCode.VALIDATION_ERROR
    assert [(detail.field, detail.message) for detail in raised.value.details] == [
        ("content", "Content cannot be empty.")
    ]


@pytest.mark.parametrize("details", [5, True, "content", {"field": "content"}, [1, {"field": 1, "message": "x"}]])
def test_ignores_details_that_are_not_a_list_of_problems(
    api: respx.MockRouter, client: Neurophic, details: object
) -> None:
    api.post("/v1/ingest").mock(return_value=json_response(400, envelope("VALIDATION_ERROR", details=details)))

    with pytest.raises(BadRequestError) as raised:
        client.ingest("user-1", "")

    assert raised.value.details == []


def test_exposes_balance_and_required_on_insufficient_credit(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/context").mock(
        return_value=json_response(402, envelope("INSUFFICIENT_CREDIT", "Top up", balance=0.1, required=0.2))
    )

    with pytest.raises(InsufficientCreditError) as raised:
        client.context("user-1", "query")

    assert (raised.value.balance, raised.value.required) == (0.1, 0.2)
    assert raised.value.body["error"]["balance"] == 0.1


def test_leaves_balance_and_required_none_when_absent_or_not_numbers(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/context").mock(
        return_value=json_response(402, envelope("INSUFFICIENT_CREDIT", balance=True, required="0.2"))
    )

    with pytest.raises(InsufficientCreditError) as raised:
        client.context("user-1", "query")

    assert (raised.value.balance, raised.value.required) == (None, None)


@pytest.mark.parametrize(
    ("status_code", "code", "error_class"),
    [
        (400, "BAD_REQUEST", BadRequestError),
        (401, "UNAUTHORIZED", AuthenticationError),
        (402, "INSUFFICIENT_CREDIT", InsufficientCreditError),
        (403, "PROJECT_SUSPENDED", PermissionDeniedError),
        (404, "NOT_FOUND", NotFoundError),
        (409, "MEMORY_LIMIT_REACHED", MemoryLimitError),
        (429, "UNKNOWN", RateLimitError),
        (500, "INTERNAL_ERROR", InternalServerError),
        (502, "UNKNOWN", InternalServerError),
        (503, "SERVICE_UNAVAILABLE", ServiceUnavailableError),
    ],
)
def test_raises_the_subclass_for_the_status(
    api: respx.MockRouter, client: Neurophic, status_code: int, code: str, error_class: type[NeurophicError]
) -> None:
    api.post("/v1/context").mock(return_value=json_response(status_code, envelope(code)))

    with pytest.raises(error_class) as raised:
        client.context("user-1", "query")

    assert type(raised.value) is error_class
    assert (raised.value.status_code, raised.value.code) == (status_code, code)


def test_service_unavailable_is_an_internal_server_error(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/context").mock(return_value=json_response(503, envelope("SERVICE_UNAVAILABLE")))

    with pytest.raises(InternalServerError):
        client.context("user-1", "query")


def test_falls_back_to_the_base_class_for_other_statuses(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/context").mock(return_value=json_response(418, envelope("TEAPOT")))

    with pytest.raises(NeurophicError) as raised:
        client.context("user-1", "query")

    assert type(raised.value) is NeurophicError
    assert raised.value.status_code == 418


def test_reports_codes_this_version_does_not_know(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/context").mock(return_value=json_response(429, envelope("NEW_CODE", "Slow down")))

    with pytest.raises(RateLimitError) as raised:
        client.context("user-1", "query")

    assert raised.value.code == "NEW_CODE"
    assert raised.value.code not in set(ErrorCode)


def test_reads_retry_after_in_seconds(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/context").mock(
        return_value=httpx.Response(503, json=envelope("SERVICE_UNAVAILABLE"), headers={"Retry-After": "120"})
    )

    with pytest.raises(ServiceUnavailableError) as raised:
        client.context("user-1", "query")

    assert raised.value.retry_after == 120


@pytest.mark.parametrize("header", ["Wed, 21 Oct 2015 07:28:00 GMT", "Fri, 31 Dec 2100 00:00:00 GMT"])
def test_reads_retry_after_as_an_http_date(api: respx.MockRouter, client: Neurophic, header: str) -> None:
    api.post("/v1/context").mock(
        return_value=httpx.Response(503, json=envelope("SERVICE_UNAVAILABLE"), headers={"Retry-After": header})
    )

    with pytest.raises(ServiceUnavailableError) as raised:
        client.context("user-1", "query")

    assert raised.value.retry_after is not None
    if header.startswith("Wed"):
        assert raised.value.retry_after == 0
    else:
        assert raised.value.retry_after > 0


@pytest.mark.parametrize("header", ["nan", "inf", "-5", "soon", "1.5", "²"])
def test_ignores_a_retry_after_it_cannot_read(api: respx.MockRouter, client: Neurophic, header: str) -> None:
    # sent as bytes: a broken edge can put any byte in a header, and httpx hands it to us as text
    api.post("/v1/context").mock(
        return_value=httpx.Response(
            503, json=envelope("SERVICE_UNAVAILABLE"), headers=[(b"Retry-After", header.encode("utf-8"))]
        )
    )

    with pytest.raises(ServiceUnavailableError) as raised:
        client.context("user-1", "query")

    assert raised.value.retry_after is None


@pytest.mark.parametrize(
    ("headers", "message"),
    [
        ({"Location": "https://api.neurophic.ai/v1/context"}, "Redirected to https://api.neurophic.ai/v1/context."),
        ({}, "Redirected with HTTP 301."),
    ],
)
def test_treats_a_redirect_as_a_configuration_error(
    api: respx.MockRouter, client: Neurophic, headers: dict[str, str], message: str
) -> None:
    api.post("/v1/context").mock(return_value=httpx.Response(301, headers=headers))

    with pytest.raises(NeurophicError) as raised:
        client.context("user-1", "query")

    assert type(raised.value) is NeurophicError
    assert (raised.value.status_code, raised.value.code) == (301, "UNKNOWN")
    assert raised.value.message == f"{message} The API never redirects; check base_url."


def test_raises_on_a_success_body_that_is_not_json(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/context").mock(return_value=httpx.Response(200, text="<html>Welcome</html>"))

    with pytest.raises(InvalidResponseError) as raised:
        client.context("user-1", "query")

    assert (raised.value.status_code, raised.value.code) == (200, "INVALID_RESPONSE")
    assert raised.value.message == "Expected a JSON body."
    assert raised.value.body == "<html>Welcome</html>"
    assert isinstance(raised.value.__cause__, ValueError)


def test_raises_on_an_empty_success_body(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/context").mock(return_value=httpx.Response(200))

    with pytest.raises(InvalidResponseError) as raised:
        client.context("user-1", "query")

    assert raised.value.message == "Expected a JSON body."
    assert raised.value.body is None


def test_reads_the_edge_error_shape_for_an_oversized_body(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/ingest").mock(return_value=json_response(413, {"error": "Request entity too large"}))

    with pytest.raises(NeurophicError) as raised:
        client.ingest("user-1", "x" * 10)

    assert type(raised.value) is NeurophicError
    assert (raised.value.status_code, raised.value.code) == (413, "UNKNOWN")
    assert raised.value.message == "Request entity too large"
    assert raised.value.body == {"error": "Request entity too large"}


def test_degrades_gracefully_on_non_json_error_bodies(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/context").mock(return_value=httpx.Response(403, text="<html>403 Forbidden</html>"))

    with pytest.raises(PermissionDeniedError) as raised:
        client.context("user-1", "query")

    assert (raised.value.status_code, raised.value.code) == (403, "UNKNOWN")
    assert raised.value.message == "<html>403 Forbidden</html>"
    assert raised.value.body == "<html>403 Forbidden</html>"


def test_falls_back_to_a_status_message_on_empty_error_bodies(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/context").mock(return_value=httpx.Response(500))

    with pytest.raises(InternalServerError) as raised:
        client.context("user-1", "query")

    assert raised.value.message == "HTTP 500 error"
    assert raised.value.body is None


def test_maps_timeouts_to_a_timeout_error(api: respx.MockRouter) -> None:
    api.post("/v1/context").mock(side_effect=httpx.ReadTimeout("timed out"))

    with Neurophic(api_key="nph_test", timeout=5) as client, pytest.raises(NeurophicTimeoutError) as raised:
        client.context("user-1", "query")

    assert (raised.value.status_code, raised.value.code) == (0, ErrorCode.TIMEOUT)
    assert raised.value.timeout == httpx.Timeout(5)
    assert raised.value.message == "Request timed out after 5 seconds."
    assert isinstance(raised.value.__cause__, httpx.ReadTimeout)


def test_says_second_not_seconds_for_one(api: respx.MockRouter) -> None:
    api.post("/v1/context").mock(side_effect=httpx.ReadTimeout("timed out"))

    with Neurophic(api_key="nph_test", timeout=1) as client, pytest.raises(NeurophicTimeoutError) as raised:
        client.context("user-1", "query")

    assert raised.value.message == "Request timed out after 1 second."


def test_describes_an_uneven_timeout_without_a_number(api: respx.MockRouter) -> None:
    api.post("/v1/context").mock(side_effect=httpx.ConnectTimeout("timed out"))

    with (
        Neurophic(api_key="nph_test", timeout=httpx.Timeout(5, connect=2)) as client,
        pytest.raises(NeurophicTimeoutError) as raised,
    ):
        client.context("user-1", "query")

    assert raised.value.message == "Request timed out."
    assert raised.value.timeout.connect == 2


def test_maps_other_network_failures_to_a_connection_error(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/context").mock(side_effect=httpx.ConnectError("Could not resolve host"))

    with pytest.raises(NeurophicConnectionError) as raised:
        client.context("user-1", "query")

    assert (raised.value.status_code, raised.value.code) == (0, ErrorCode.CONNECTION_ERROR)
    assert isinstance(raised.value.__cause__, httpx.ConnectError)


def test_a_reply_that_breaks_off_is_a_connection_error(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/context").mock(side_effect=httpx.ReadError("connection reset while reading"))

    with pytest.raises(NeurophicConnectionError) as raised:
        client.context("user-1", "query")

    assert isinstance(raised.value.__cause__, httpx.ReadError)


def test_lets_an_error_from_the_users_own_response_hook_through(api: respx.MockRouter) -> None:
    api.post("/v1/context").mock(return_value=json_response(401, envelope("UNAUTHORIZED")))
    http = httpx.Client(event_hooks={"response": [lambda response: response.raise_for_status()]})

    with Neurophic(api_key="nph_test", http_client=http) as client, pytest.raises(httpx.HTTPStatusError):
        client.context("user-1", "query")

    http.close()


def test_every_error_is_a_neurophic_error(api: respx.MockRouter, client: Neurophic) -> None:
    api.post("/v1/context").mock(side_effect=httpx.ConnectError("Could not resolve host"))

    with pytest.raises(NeurophicError):
        client.context("user-1", "query")


@pytest.mark.parametrize(
    "error",
    [
        error_from_response(httpx.Response(401, json=envelope("UNAUTHORIZED", "Invalid API key"))),
        error_from_response(
            httpx.Response(
                400,
                json=envelope(
                    "VALIDATION_ERROR", details=[{"field": "content", "message": "Content cannot be empty."}]
                ),
            )
        ),
        error_from_response(httpx.Response(503, headers={"Retry-After": "30"})),
        NeurophicTimeoutError(httpx.Timeout(5)),
        NeurophicConnectionError(),
        InvalidResponseError("Expected a JSON body.", status_code=200, body="<html>"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_errors_survive_pickling_and_copying(error: NeurophicError) -> None:
    for clone in (pickle.loads(pickle.dumps(error)), copy.copy(error), copy.deepcopy(error)):
        assert type(clone) is type(error)
        assert str(clone) == str(error)
        assert clone.__dict__ == error.__dict__
