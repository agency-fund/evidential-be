"""Walks every route's parameters and bodies, and reports each datetime that accepts a value without a UTC offset."""

import datetime as dt
from collections.abc import Iterable, Iterator
from typing import Annotated, Any

from fastapi import Body, FastAPI, Query
from fastapi.dependencies.utils import get_flat_dependant
from fastapi.routing import APIRoute
from pydantic import AwareDatetime, BaseModel, TypeAdapter
from starlette.routing import BaseRoute

from xngin.apiserver.main import app

# Only the recursive walk below reaches this route, so the test fails if the walk stops descending.
CANARY_ROUTE = "/v1/m/organizations/{organization_id}/datasources/{datasource_id}/experiments/{experiment_id}/snapshots"


def _api_routes(routes: Iterable[BaseRoute]) -> Iterator[APIRoute]:
    for route in routes:
        if isinstance(route, APIRoute):
            yield route
        elif hasattr(route, "original_router"):
            yield from _api_routes(route.original_router.routes)


def _naive_datetimes(schema: Any, path: tuple[str, ...]) -> Iterator[str]:
    if isinstance(schema, list | tuple):
        for item in schema:
            yield from _naive_datetimes(item, path)
        return
    if not isinstance(schema, dict):
        return
    kind = schema.get("type")
    if kind == "datetime" and schema.get("tz_constraint") != "aware":
        yield ".".join(path) or "(value)"
    if kind in {"model", "dataclass"} and "cls" in schema:
        path = (*path, schema["cls"].__name__)
    for key, value in schema.items():
        if key in {"config", "metadata", "serialization", "cls"}:
            continue
        if kind in {"model-fields", "typed-dict", "dataclass-args"} and key == "fields":
            fields = value.items() if isinstance(value, dict) else ((f["name"], f) for f in value)
            for name, field in fields:
                yield from _naive_datetimes(field, (*path, name))
        else:
            yield from _naive_datetimes(value, path)


def _naive_request_datetimes(routes: Iterable[BaseRoute]) -> list[str]:
    found: set[str] = set()
    for route in _api_routes(routes):
        flat = get_flat_dependant(route.dependant)
        methods = "/".join(sorted(route.methods or []))
        for param in (
            *flat.path_params,
            *flat.query_params,
            *flat.header_params,
            *flat.cookie_params,
            *flat.body_params,
        ):
            adapter: TypeAdapter[Any] = TypeAdapter(Annotated[param.field_info.annotation, param.field_info])  # type: ignore[arg-type]
            found.update(
                f"{methods} {route.path} {param.alias} -> {where}"
                for where in _naive_datetimes(adapter.core_schema, ())
            )
    return sorted(found)


def test_request_datetimes_require_a_utc_offset():
    assert CANARY_ROUTE in {route.path for route in _api_routes(app.routes)}

    problems = _naive_request_datetimes(app.routes)
    assert not problems, "Declare request datetimes as pydantic.AwareDatetime:\n" + "\n".join(problems)


def test_naive_datetimes_are_reported():
    class Inner(BaseModel):
        at: dt.datetime | None = None
        aware_at: AwareDatetime | None = None

    class Outer(BaseModel):
        inner: Inner

    probe = FastAPI()

    @probe.post("/probe")
    def handler(
        body: Annotated[Outer, Body()],
        since: Annotated[dt.datetime, Query()],
        until: Annotated[AwareDatetime, Query()],
    ) -> None: ...

    assert _naive_request_datetimes(probe.routes) == [
        "POST /probe body -> Outer.inner.Inner.at",
        "POST /probe since -> (value)",
    ]
