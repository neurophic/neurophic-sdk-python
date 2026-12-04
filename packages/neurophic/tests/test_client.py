"""Constructing and configuring a client."""

from __future__ import annotations

import httpx
import pytest
import respx

from neurophic import Neurophic, __version__
from tests.helpers import json_response, last_request, queued_ingest, sent_timeout


def test_requires_an_api_key() -> None:
    with pytest.raises(ValueError, match="api_key is required"):
        Neurophic()


def test_reads_the_api_key_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUROPHIC_API_KEY", "nph_env")

    with Neurophic() as client:
        assert isinstance(client, Neurophic)


def test_sends_the_standard_headers(api: respx.MockRouter, client: Neurophic) -> None:
    route = queued_ingest(api)

    client.ingest("user-1", "User prefers oat milk")

    request = last_request(route)
    assert str(request.url) == "https://api.neurophic.ai/v1/ingest"
    assert request.headers["authorization"] == "Bearer nph_test"
    assert request.headers["user-agent"] == f"neurophic-python/{__version__}"
    assert request.headers["accept"] == "application/json"
    assert request.headers["content-type"] == "application/json"


def test_reads_the_base_url_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUROPHIC_BASE_URL", "https://stage.example.test/")

    with respx.mock(assert_all_called=False) as api:
        route = api.post("https://stage.example.test/v1/context").mock(return_value=json_response(200, {"result": ""}))

        with Neurophic(api_key="nph_test") as client:
            client.context("user-1", "query")

        assert str(last_request(route).url) == "https://stage.example.test/v1/context"


def test_prefers_an_explicit_base_url_over_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUROPHIC_BASE_URL", "https://stage.example.test")

    with respx.mock(assert_all_called=False) as api:
        route = api.post("https://other.example.test/v1/context").mock(return_value=json_response(200, {"result": ""}))

        with Neurophic(api_key="nph_test", base_url="https://other.example.test") as client:
            client.context("user-1", "query")

        assert str(last_request(route).url) == "https://other.example.test/v1/context"


def test_trims_trailing_slashes_from_the_base_url() -> None:
    with respx.mock(assert_all_called=False) as api:
        route = api.post("https://example.test/v1/context").mock(return_value=json_response(200, {"result": ""}))

        with Neurophic(api_key="nph_test", base_url="https://example.test///") as client:
            client.context("user-1", "query")

        assert str(last_request(route).url) == "https://example.test/v1/context"


def test_applies_the_default_timeout_to_every_step(api: respx.MockRouter, client: Neurophic) -> None:
    route = queued_ingest(api)

    client.ingest("user-1", "Content")

    assert sent_timeout(route) == {"connect": 30.0, "read": 30.0, "write": 30.0, "pool": 30.0}


def test_keeps_the_timeout_of_a_provided_http_client(api: respx.MockRouter) -> None:
    route = queued_ingest(api)

    with httpx.Client(timeout=httpx.Timeout(99)) as http, Neurophic(api_key="nph_test", http_client=http) as client:
        client.ingest("user-1", "Content")

    assert sent_timeout(route)["read"] == 99.0


def test_an_explicit_timeout_overrides_a_provided_http_client(api: respx.MockRouter) -> None:
    route = queued_ingest(api)

    with (
        httpx.Client(timeout=httpx.Timeout(99)) as http,
        Neurophic(api_key="nph_test", http_client=http, timeout=5) as client,
    ):
        client.ingest("user-1", "Content")

    assert sent_timeout(route)["read"] == 5.0


def test_accepts_an_httpx_timeout_and_none(api: respx.MockRouter) -> None:
    route = queued_ingest(api)

    with Neurophic(api_key="nph_test", timeout=httpx.Timeout(5, connect=2)) as client:
        client.ingest("user-1", "Content")
    assert sent_timeout(route) == {"connect": 2.0, "read": 5.0, "write": 5.0, "pool": 5.0}

    with Neurophic(api_key="nph_test", timeout=None) as client:
        client.ingest("user-1", "Content")
    assert sent_timeout(route) == {"connect": None, "read": None, "write": None, "pool": None}


def test_closes_its_own_http_client_and_leaves_a_provided_one_open() -> None:
    own = Neurophic(api_key="nph_test")
    own.close()
    assert own._http.is_closed

    http = httpx.Client()
    provided = Neurophic(api_key="nph_test", http_client=http)
    provided.close()
    assert not http.is_closed
    http.close()
