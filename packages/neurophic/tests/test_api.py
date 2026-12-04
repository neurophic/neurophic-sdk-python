"""The pure request layer: how arguments go on the wire."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

import pytest

from neurophic import MemoryRole, RerankMode, __version__
from neurophic._api import encode, headers, json_body, memory_path, query_params


@pytest.mark.parametrize(
    ("value", "wire"),
    [
        (
            datetime(2026, 3, 14, 10, 30, 0, 250000, tzinfo=timezone(timedelta(hours=1))),
            "2026-03-14T10:30:00.250+01:00",
        ),
        (datetime(2026, 3, 14, 10, 30), "2026-03-14T10:30:00.000+00:00"),
        (date(2026, 8, 19), "2026-08-19"),
        (MemoryRole.ASSISTANT, "assistant"),
        (RerankMode.THOROUGH, "thorough"),
        ([MemoryRole.USER, "assistant"], ["user", "assistant"]),
        ((MemoryRole.USER,), ["user"]),
        ("2026-08-01", "2026-08-01"),
        (10, 10),
        (True, True),
        (None, None),
    ],
    ids=["aware datetime", "naive datetime", "date", "role", "rerank", "list", "tuple", "text", "int", "bool", "none"],
)
def test_encodes_arguments_for_the_wire(value: Any, wire: Any) -> None:
    assert encode(value) == wire


def test_json_body_drops_none_and_keeps_false_and_zero() -> None:
    assert json_body({"a": None, "b": False, "c": 0, "d": MemoryRole.USER}) == {"b": False, "c": 0, "d": "user"}


def test_query_params_drops_none_and_spells_booleans_and_numbers() -> None:
    assert query_params({"a": None, "b": True, "c": False, "d": 2, "e": "x"}) == {
        "b": "true",
        "c": "false",
        "d": "2",
        "e": "x",
    }


def test_memory_path_quotes_the_id_and_refuses_an_empty_one() -> None:
    assert memory_path("mem 1/2") == "/v1/memories/mem%201%2F2"
    with pytest.raises(ValueError, match="memory_id is required"):
        memory_path("")


def test_headers_carry_the_key_and_the_client_version() -> None:
    assert headers("nph_x") == {
        "Authorization": "Bearer nph_x",
        "User-Agent": f"neurophic-python/{__version__}",
        "Accept": "application/json",
    }
