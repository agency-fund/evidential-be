"""Cursor-based pagination utilities following Google AIP-158."""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Any, Literal

from chafernet import Context, InvalidTokenError
from fastapi import Depends, Query, Request
from fastapi.dependencies.utils import get_flat_dependant
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Select, and_, or_
from sqlalchemy.sql.elements import SQLColumnExpression

from xngin.apiserver import flags
from xngin.apiserver.routers.auth.auth_dependencies import require_user_from_token
from xngin.apiserver.routers.auth.token_cryptor import TokenCryptor
from xngin.apiserver.sqla import tables

DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100
MAX_PAGE_TOKEN_AGE_SECONDS = 3 * 24 * 60 * 60
PAGE_TOKEN_DOMAIN = "xngin-page-token.v1"  # noqa: S105
PAGE_TOKEN_PREFIX = "xp_"  # noqa: S105
# Query parameters that may change from one page to the next without invalidating the page token.
PAGINATION_QUERY_PARAMETERS = frozenset({"page_size", "page_token", "skip"})

# Page tokens share the session token keyset; their Context keeps them from being accepted as session tokens.
_page_token_cryptor = TokenCryptor(
    ttl=MAX_PAGE_TOKEN_AGE_SECONDS,
    keyset_env_var=flags.ENV_SESSION_TOKEN_KEYSET,
    local_keyset_filename=flags.SESSION_TOKEN_LOCAL_KEYSET_FILE,
    prefix=PAGE_TOKEN_PREFIX,
)


class InvalidPageTokenError(Exception):
    """Raised when a page token is missing required fields or has invalid values."""

    def __init__(self, message: str = "Invalid page token"):
        super().__init__(message)


def page_token_context(route_name: str, user_id: str, parameters: Mapping[str, Sequence[str]]) -> Context:
    """Returns the Context that binds page tokens to the request that they were issued for.

    A token is accepted only by the same route and user, and only with the same values of every parameter that
    decides which rows the result contains. That is every path parameter and declared query parameter except
    page_token, page_size, and skip. Those three only choose where to read within the result, so a client may change
    them between pages. Binding the rest keeps a token's cursor from being applied to a different result, where it
    could expose rows the original request would not have returned. Repeated values may be given in any order.

    Declared query parameters are compared as sent: omitting a parameter and sending its default value are different
    requests, so a token issued for one is rejected by the other.
    """
    canonical = json.dumps(
        {name: sorted(values) for name, values in parameters.items()}, sort_keys=True, separators=(",", ":")
    )
    return Context(PAGE_TOKEN_DOMAIN, route_name.encode(), user_id.encode(), canonical.encode())


def _bound_query_parameters(route: APIRoute) -> frozenset[str]:
    """Returns the names of the query parameters that the route declares, other than the pagination parameters.

    These come from the route as its router declares it, so a dependency that include_router() adds is not included.
    """
    declared = {param.alias for param in get_flat_dependant(route.dependant).query_params}
    return frozenset(declared - PAGINATION_QUERY_PARAMETERS)


def _request_parameters(request: Request, route: APIRoute) -> dict[str, list[str]]:
    """Returns the request's path parameters and declared query parameters, as sent, keyed by kind and name.

    Undeclared query parameters, such as a client's cache-busting parameter, are not included.
    """
    parameters = {f"path:{name}": [str(value)] for name, value in request.path_params.items()}
    for name in _bound_query_parameters(route):
        if values := request.query_params.getlist(name):
            parameters[f"query:{name}"] = values
    return parameters


class PageCursor(BaseModel):
    """The data encrypted within an opaque page token. The token itself carries the time it was issued."""

    model_config = ConfigDict(serialize_by_alias=True, extra="forbid", populate_by_name=True)
    keys: list[Any] = Field(validation_alias="k", serialization_alias="k", min_length=1)


def _encode_datetime(value: datetime) -> str:
    """Encode a datetime value for cursor serialization."""
    return value.isoformat()


def _decode_datetime(value: Any) -> datetime:
    """Decode a datetime value from cursor serialization."""
    try:
        return datetime.fromisoformat(value)
    except Exception as exc:
        raise InvalidPageTokenError() from exc


def _encode_numeric(value: object) -> int | float:
    """Encode an int/float value for cursor serialization."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidPageTokenError()
    return value


def _decode_numeric(value: object) -> int | float:
    """Decode an int/float value from cursor serialization."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidPageTokenError()
    return value


def _encode_bool(value: object) -> int:
    """Encode a bool value for cursor serialization as 0 or 1."""
    if not isinstance(value, bool):
        raise InvalidPageTokenError()
    return 1 if value else 0


def _decode_bool(value: object) -> bool:
    """Decode a bool value from cursor serialization (expects integer 0 or 1)."""
    if isinstance(value, bool) or not isinstance(value, int) or value not in {0, 1}:
        raise InvalidPageTokenError()
    return value == 1


@dataclass(frozen=True)
class PaginationQuery:
    """Describes the pagination request parameters, and the context that the request's page tokens are bound to."""

    page_size: int
    page_token: str | None
    context: Context
    skip: int = 0


def _make_pagination_query_params(
    *,
    default_page_size: int = DEFAULT_PAGE_SIZE,
    max_page_size: int | None = MAX_PAGE_SIZE,
) -> Callable[..., PaginationQuery]:
    """Build a FastAPI dependency for cursor pagination with per-endpoint limits.

    The dependency requires an authenticated user, and binds page tokens to the route's name, that user, and
    the request's path parameters and declared query parameters other than the pagination parameters.
    Pass max_page_size=None to remove the upper bound entirely.
    """
    if max_page_size is not None and default_page_size > max_page_size:
        raise ValueError("default_page_size must not exceed max_page_size")

    limit: Mapping[str, Any] = {"le": max_page_size} if max_page_size is not None else {}
    size_query = Query(description="Maximum number of items to return per page.", ge=1, **limit)

    def dep(
        request: Request,
        user: Annotated[tables.User, Depends(require_user_from_token)],
        page_size: Annotated[int, size_query] = default_page_size,
        page_token: Annotated[
            str | None, Query(description="Token from a previous response to fetch the next page.")
        ] = None,
        skip: Annotated[
            int,
            Query(
                description="Number of items to skip after page_token (or from the start when page_token is omitted).",
                ge=0,
            ),
        ] = 0,
    ) -> PaginationQuery:
        route = request.scope.get("route")
        if not isinstance(route, APIRoute):
            raise TypeError("Pagination is only supported on API routes.")
        return PaginationQuery(
            page_size=page_size,
            page_token=page_token or None,
            context=page_token_context(route.name, user.id, _request_parameters(request, route)),
            skip=skip,
        )

    return dep


pagination_query_params = _make_pagination_query_params()

unbounded_pagination_query_params = _make_pagination_query_params(max_page_size=None)


@dataclass(frozen=True)
class SortField:
    """Describes one ordered field used for seek-pagination and token generation.

    `column` is the SQLAlchemy expression used to build ORDER BY and cursor WHERE
    predicates.

    `attr` is the attribute name read from each returned row object when building
    the next page token. In other words, for each row in `build_next_page_token`,
    the value is read via `getattr(row, attr)`. For ORM queries this should match
    the mapped model attribute name (for example, `created_at` or `id`).

    Use the static factories when possible:
    - `SortField.timestamp(...)` for datetime values
    - `SortField.numeric(...)` for int/float values
    - `SortField.bool(...)` for bool values (serialized as 0/1)
    """

    column: SQLColumnExpression[Any]
    attr: str
    direction: Literal["asc", "desc"] = "desc"
    encode: Callable[[Any], Any] = lambda value: value
    decode: Callable[[Any], Any] = lambda value: value

    @staticmethod
    def timestamp(
        column: SQLColumnExpression[Any],
        attr: str,
        direction: Literal["asc", "desc"] = "desc",
    ) -> SortField:
        """Create a SortField for datetime values."""
        return SortField(
            column=column,
            attr=attr,
            direction=direction,
            encode=_encode_datetime,
            decode=_decode_datetime,
        )

    @staticmethod
    def numeric(
        column: SQLColumnExpression[Any],
        attr: str,
        direction: Literal["asc", "desc"] = "desc",
    ) -> SortField:
        """Create a SortField for int/float values."""
        return SortField(
            column=column,
            attr=attr,
            direction=direction,
            encode=_encode_numeric,
            decode=_decode_numeric,
        )

    @staticmethod
    def bool(
        column: SQLColumnExpression[Any],
        attr: str,
        direction: Literal["asc", "desc"] = "desc",
    ) -> SortField:
        """Create a SortField for bool values serialized as 0/1."""
        return SortField(
            column=column,
            attr=attr,
            direction=direction,
            encode=_encode_bool,
            decode=_decode_bool,
        )


def _encode_page_token(values: Sequence[Any], context: Context) -> str:
    """Encode a cursor position as an opaque, URL-safe, encrypted and authenticated page token."""
    cursor = PageCursor(keys=list(values))
    return _page_token_cryptor.encrypt(cursor.model_dump_json(), context)


def _decode_page_token(token: str, context: Context) -> PageCursor:
    """Decode a page token into a PageCursor.

    Raises InvalidPageTokenError if the token is malformed, was not issued for this context, or has expired.
    """
    try:
        raw = _page_token_cryptor.decrypt(token, context)
    except InvalidTokenError as exc:
        raise InvalidPageTokenError() from exc
    try:
        return PageCursor.model_validate_json(raw)
    except Exception as exc:
        raise InvalidPageTokenError() from exc


def paginate(
    query: Select[Any],
    ordering: Sequence[SortField],
    pagination: PaginationQuery,
) -> Select[Any]:
    """Apply cursor-based WHERE, ORDER BY, OFFSET, and LIMIT.

    ordering must define a deterministic order, usually with a unique tie-breaker
    (e.g. id) as the last field.
    Fetches page_size + 1 rows so the caller can detect a next page.

    Raises InvalidPageTokenError if page_token is present but invalid.
    """
    if not ordering:
        raise ValueError("ordering must not be empty")
    if pagination.skip < 0:
        raise ValueError("skip must be non-negative")

    order_by = [field.column.desc() if field.direction == "desc" else field.column.asc() for field in ordering]
    query = query.order_by(None).order_by(*order_by)

    if pagination.page_token:
        cursor = _decode_page_token(pagination.page_token, pagination.context)
        if len(cursor.keys) != len(ordering):
            raise InvalidPageTokenError()
        try:
            cursor_values = [field.decode(value) for field, value in zip(ordering, cursor.keys, strict=True)]
        except InvalidPageTokenError:
            raise
        except Exception as exc:
            raise InvalidPageTokenError() from exc
        # Expand lexicographic cursor comparison into OR-of-prefix predicates. This allows mixed-direction orderings
        # (e.g. score DESC, id ASC).
        disjuncts = []
        for idx, field in enumerate(ordering):
            prefix = [ordering[prefix_idx].column == cursor_values[prefix_idx] for prefix_idx in range(idx)]
            op = field.column < cursor_values[idx] if field.direction == "desc" else field.column > cursor_values[idx]
            disjuncts.append(and_(*prefix, op))
        query = query.where(or_(*disjuncts))

    if pagination.skip:
        query = query.offset(pagination.skip)
    return query.limit(pagination.page_size + 1)


def build_next_page_token(
    rows: list[Any],
    ordering: Sequence[SortField],
    pagination: PaginationQuery,
) -> tuple[list[Any], str]:
    """Given rows (possibly page_size+1 long), return (trimmed_rows, next_page_token).

    If len(rows) > page_size, trims to page_size and builds a token from the
    last included row. Otherwise returns "" indicating no more pages.
    """
    if len(rows) > pagination.page_size:
        rows = rows[: pagination.page_size]
        last = rows[-1]
        values = [field.encode(getattr(last, field.attr)) for field in ordering]
        token = _encode_page_token(values, pagination.context)
        return rows, token
    return rows, ""
