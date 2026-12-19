import base64
import json
import os
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Annotated

import pytest
from chafernet import Chafernet
from fastapi import APIRouter, Depends, Query
from fastapi.routing import APIRoute
from sqlalchemy import Column, Engine, Integer, MetaData, String, Table, create_engine, select

# ruff: noqa: PLC2701
from xngin.apiserver import flags
from xngin.apiserver.pagination import (
    MAX_PAGE_TOKEN_AGE_SECONDS,
    PAGE_TOKEN_PREFIX,
    InvalidPageTokenError,
    PaginationQuery,
    SortField,
    _bound_query_parameters,
    _decode_datetime,
    _decode_page_token,
    _encode_datetime,
    _encode_page_token,
    build_next_page_token,
    page_token_context,
    paginate,
    pagination_query_params,
)

CTX = page_token_context("test_operation", "u_test", {"query:status": ["a", "b"]})


@pytest.fixture(name="engine")
def fixture_engine():
    engine = create_engine("sqlite:///:memory:")
    try:
        yield engine
    finally:
        engine.dispose()


def test_page_token_round_trip():
    token = _encode_page_token(["sn_abc123", 42], CTX)
    assert token.startswith(PAGE_TOKEN_PREFIX)
    assert _decode_page_token(token, CTX).keys == ["sn_abc123", 42]


def test_page_token_round_trip_with_microseconds():
    ts = datetime(2025, 6, 15, 10, 30, 0, 123456, tzinfo=UTC)
    token = _encode_page_token([_encode_datetime(ts), "ev_xyz"], CTX)
    cursor = _decode_page_token(token, CTX)
    assert _decode_datetime(cursor.keys[0]) == ts
    assert cursor.keys[1] == "ev_xyz"


@pytest.mark.parametrize(
    "other_context",
    [
        page_token_context("other_operation", "u_test", {"query:status": ["a", "b"]}),
        page_token_context("test_operation", "u_other", {"query:status": ["a", "b"]}),
        page_token_context("test_operation", "u_test", {"query:status": ["a"]}),
        page_token_context("test_operation", "u_test", {"query:status": ["a", "b"], "query:tag": [""]}),
    ],
    ids=["other_operation", "other_user", "other_values", "extra_query_parameter"],
)
def test_decode_rejects_token_from_another_context(other_context):
    token = _encode_page_token(["v1"], CTX)
    with pytest.raises(InvalidPageTokenError, match="Invalid page token"):
        _decode_page_token(token, other_context)


@pytest.mark.parametrize("prefix", ["", PAGE_TOKEN_PREFIX], ids=["unprefixed", "prefixed"])
def test_decode_rejects_unsigned_token(prefix):
    unsigned = base64.urlsafe_b64encode(json.dumps({"k": [1, 2]}).encode()).decode()
    with pytest.raises(InvalidPageTokenError, match="Invalid page token"):
        _decode_page_token(prefix + unsigned, CTX)


@pytest.mark.parametrize(
    "issued_at",
    [
        int(time.time()) - MAX_PAGE_TOKEN_AGE_SECONDS - 1,
        int(time.time()) + 3600,
    ],
    ids=["expired", "future"],
)
def test_decode_rejects_token_outside_its_time_window(issued_at):
    chafernet = Chafernet(os.environ[flags.ENV_SESSION_TOKEN_KEYSET])
    token = PAGE_TOKEN_PREFIX + chafernet.encrypt(b'{"k":["v1"]}', CTX, current_time=issued_at)
    with pytest.raises(InvalidPageTokenError, match="Invalid page token"):
        _decode_page_token(token, CTX)


def test_decode_rejects_authentic_token_with_invalid_payload():
    chafernet = Chafernet(os.environ[flags.ENV_SESSION_TOKEN_KEYSET])
    token = PAGE_TOKEN_PREFIX + chafernet.encrypt(b'{"k":[]}', CTX)
    with pytest.raises(InvalidPageTokenError, match="Invalid page token"):
        _decode_page_token(token, CTX)


def test_page_token_context_ignores_order_of_values():
    token = _encode_page_token(["v1"], CTX)
    same = page_token_context("test_operation", "u_test", {"query:status": ["b", "a"]})
    assert _decode_page_token(token, same).keys == ["v1"]


def test_paginate_supports_multi_field_cursor_desc(engine: Engine):
    metadata = MetaData()
    events = Table(
        "events",
        metadata,
        Column("id", String, primary_key=True),
        Column("score", Integer, nullable=False),
    )
    metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(
            events.insert(),
            [
                {"id": "e", "score": 5},
                {"id": "d", "score": 5},
                {"id": "c", "score": 5},
                {"id": "z", "score": 4},
                {"id": "a", "score": 3},
            ],
        )
        token = _encode_page_token([5, "d"], CTX)
        query = paginate(
            select(events.c.score, events.c.id),
            [
                SortField.numeric(column=events.c.score, attr="score", direction="desc"),
                SortField(column=events.c.id, attr="id", direction="desc"),
            ],
            PaginationQuery(page_size=10, page_token=token, context=CTX),
        )
        rows = conn.execute(query).all()
    assert rows == [(5, "c"), (4, "z"), (3, "a")]


def test_paginate_supports_multi_field_cursor_mixed_directions_with_tiebreaker(engine: Engine):
    metadata = MetaData()
    events = Table(
        "events",
        metadata,
        Column("id", String, primary_key=True),
        Column("score", Integer, nullable=False),
    )
    metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(
            events.insert(),
            [
                {"id": "m", "score": 6},
                {"id": "a", "score": 5},
                {"id": "b", "score": 5},
                {"id": "d", "score": 5},
                {"id": "w", "score": 4},
                {"id": "x", "score": 4},
            ],
        )
        token = _encode_page_token([5, "b"], CTX)
        query = paginate(
            select(events.c.score, events.c.id),
            [
                SortField.numeric(column=events.c.score, attr="score", direction="desc"),
                SortField(column=events.c.id, attr="id", direction="asc"),
            ],
            PaginationQuery(page_size=10, page_token=token, context=CTX),
        )
        rows = conn.execute(query).all()
    assert rows == [(5, "d"), (4, "w"), (4, "x")]


def test_paginate_applies_skip_after_cursor(engine: Engine):
    metadata = MetaData()
    events = Table(
        "events",
        metadata,
        Column("id", String, primary_key=True),
        Column("score", Integer, nullable=False),
    )
    metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(
            events.insert(),
            [
                {"id": "e", "score": 5},
                {"id": "d", "score": 5},
                {"id": "c", "score": 5},
                {"id": "z", "score": 4},
                {"id": "a", "score": 3},
            ],
        )
        token = _encode_page_token([5, "d"], CTX)
        query = paginate(
            select(events.c.score, events.c.id),
            [
                SortField.numeric(column=events.c.score, attr="score", direction="desc"),
                SortField(column=events.c.id, attr="id", direction="desc"),
            ],
            PaginationQuery(page_size=10, page_token=token, context=CTX, skip=1),
        )
        rows = conn.execute(query).all()
    assert rows == [(4, "z"), (3, "a")]


def test_paginate_rejects_cursor_with_wrong_field_count(engine: Engine):
    metadata = MetaData()
    events = Table(
        "events",
        metadata,
        Column("id", String, primary_key=True),
        Column("score", Integer, nullable=False),
    )
    metadata.create_all(engine)
    token = _encode_page_token([5], CTX)
    with pytest.raises(InvalidPageTokenError, match="Invalid page token"):
        paginate(
            select(events.c.score, events.c.id),
            [
                SortField.numeric(column=events.c.score, attr="score", direction="desc"),
                SortField(column=events.c.id, attr="id", direction="desc"),
            ],
            PaginationQuery(page_size=10, page_token=token, context=CTX),
        )


def test_sortfield_bool_serializes_as_zero_or_one():
    field = SortField.bool(Column("is_active"), attr="is_active", direction="desc")
    assert field.encode(True) == 1
    assert field.encode(False) == 0
    assert field.decode(1) is True
    assert field.decode(0) is False
    with pytest.raises(InvalidPageTokenError, match="Invalid page token"):
        field.decode(2)


def test_build_next_page_token_no_more_pages():
    rows = [
        SimpleNamespace(created_at=datetime(2025, 1, 2, tzinfo=UTC), id="b"),
        SimpleNamespace(created_at=datetime(2025, 1, 1, tzinfo=UTC), id="a"),
    ]
    sort_fields = [
        SortField.timestamp(column=Column("created_at"), attr="created_at", direction="desc"),
        SortField(column=Column("id"), attr="id", direction="desc"),
    ]
    trimmed, token = build_next_page_token(
        rows, sort_fields, PaginationQuery(page_size=5, page_token=None, context=CTX)
    )
    assert trimmed == rows
    assert token == ""


def test_build_next_page_token_has_more_pages():
    rows = [
        SimpleNamespace(created_at=datetime(2025, 1, 3, tzinfo=UTC), id="c"),
        SimpleNamespace(created_at=datetime(2025, 1, 2, tzinfo=UTC), id="b"),
        SimpleNamespace(created_at=datetime(2025, 1, 1, tzinfo=UTC), id="a"),
    ]
    sort_fields = [
        SortField.timestamp(column=Column("created_at"), attr="created_at", direction="desc"),
        SortField(column=Column("id"), attr="id", direction="desc"),
    ]
    trimmed, token = build_next_page_token(
        rows, sort_fields, PaginationQuery(page_size=2, page_token=None, context=CTX)
    )
    assert len(trimmed) == 2
    assert trimmed[0].id == "c"
    assert trimmed[1].id == "b"
    assert token != ""
    cursor = _decode_page_token(token, CTX)
    assert _decode_datetime(cursor.keys[0]) == datetime(2025, 1, 2, tzinfo=UTC)
    assert cursor.keys[1] == "b"


def test_build_next_page_token_exact_page_size():
    rows = [
        SimpleNamespace(created_at=datetime(2025, 1, 2, tzinfo=UTC), id="b"),
        SimpleNamespace(created_at=datetime(2025, 1, 1, tzinfo=UTC), id="a"),
    ]
    sort_fields = [
        SortField.timestamp(column=Column("created_at"), attr="created_at", direction="desc"),
        SortField(column=Column("id"), attr="id", direction="desc"),
    ]
    trimmed, token = build_next_page_token(
        rows, sort_fields, PaginationQuery(page_size=2, page_token=None, context=CTX)
    )
    assert len(trimmed) == 2
    assert token == ""


def test_bound_query_parameters_are_declared_parameters_other_than_pagination():
    router = APIRouter()

    @router.get("/things/{thing_id}")
    def list_things(
        thing_id: str,
        pagination: Annotated[PaginationQuery, Depends(pagination_query_params)],
        status: Annotated[list[str] | None, Query(alias="state")] = None,
        name_contains: str | None = None,
    ):
        del thing_id, pagination, status, name_contains

    route = router.routes[0]
    assert isinstance(route, APIRoute)
    assert _bound_query_parameters(route) == {"state", "name_contains"}
