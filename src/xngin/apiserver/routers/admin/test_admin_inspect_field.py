"""Tests of the field inspection endpoint, which summarizes a field's values for the filter builder."""

import json
import math
import threading
import time
from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy
from chafernet import Keyset
from sqlalchemy import (
    Column,
    Date,
    DateTime,
    Double,
    Engine,
    MetaData,
    String,
    Table,
    event,
    insert,
    select,
    text,
    update,
)
from sqlalchemy.orm import Session

from xngin.apiserver import database
from xngin.apiserver.dwh import queries
from xngin.apiserver.dwh.dwh_session import DwhSession
from xngin.apiserver.exceptions_common import DwhBytesBilledLimitError, DwhTimeoutError
from xngin.apiserver.routers.admin.admin_api import field_summary_aad
from xngin.apiserver.routers.admin.admin_api_types import (
    BooleanSummary,
    CreateDatasourceRequest,
    CreateOrganizationRequest,
    ExemplarsSummary,
    ExtentSummary,
    FieldValueCount,
    NoSummary,
    UpdateDatasourceRequest,
)
from xngin.apiserver.routers.common_enums import DataType, NoSummaryReason
from xngin.apiserver.settings import Dsn
from xngin.apiserver.sqla import tables
from xngin.apiserver.testing.admin_api_client import AdminAPIClient
from xngin.apiserver.testing.assertions import expect_status_code
from xngin.apiserver.testing.helpers import convert_dwh_to_create_api_dsn, get_queries_test_uri
from xngin.xsecrets import nacl_provider, noop_provider, secretservice
from xngin.xsecrets.constants import SERIALIZED_ENCRYPTED_VALUE_PREFIX
from xngin.xsecrets.provider import Registry

pytest_plugins = ("xngin.apiserver.dwh.dwh_test_helpers",)

TABLE = "test_field_summary"
EMPTY_TABLE = "test_field_summary_empty"


@pytest.fixture(name="datasource_id")
def fixture_datasource_id(aclient: AdminAPIClient, field_summary_tables) -> str:
    """A datasource connected to the database holding field_summary_tables."""
    org_id = aclient.create_organizations(body=CreateOrganizationRequest(name="inspect field")).data.id
    dsn = Dsn.from_url(get_queries_test_uri().connect_url.render_as_string(hide_password=False))
    return aclient.create_datasource(
        body=CreateDatasourceRequest(
            organization_id=org_id,
            name="inspect field",
            dsn=convert_dwh_to_create_api_dsn(dsn),
            enable_field_summaries=True,
        )
    ).data.id


@pytest.fixture(name="nacl_secrets")
def fixture_nacl_secrets(datasource_id, monkeypatch):
    """Encrypts with a new nacl key. Call the returned function to replace the key with another.

    The noop backend that tests use by default ignores the AAD. It stays registered to read the datasource's secrets.
    """

    def use_new_key():
        registry = Registry()
        noop_provider.initialize(registry)
        nacl_provider.initialize(registry, keyset=Keyset.generate())
        monkeypatch.setattr(secretservice, "_SERVICE", secretservice.SecretService(registry, nacl_provider.NAME))

    use_new_key()
    return use_new_key


@pytest.fixture(name="dwh_statements")
def fixture_dwh_statements(datasource_id):
    """Captures the SQL text of every statement executed by any engine during the test."""
    statements: list[str] = []

    def capture(_conn, _cursor, statement, _parameters, _context, _executemany):
        statements.append(statement)

    event.listen(Engine, "before_cursor_execute", capture)
    try:
        yield statements
    finally:
        event.remove(Engine, "before_cursor_execute", capture)


def summary_queries(statements: list[str]) -> list[str]:
    """Returns the captured statements that read TABLE. Reflection names the table only in bind parameters."""
    return [s for s in statements if TABLE in s]


def cached_rows(xngin_session: Session, datasource_id: str) -> list[tables.DatasourceFieldsInspected]:
    xngin_session.expire_all()
    return list(
        xngin_session.scalars(
            select(tables.DatasourceFieldsInspected).where(
                tables.DatasourceFieldsInspected.datasource_id == datasource_id
            )
        )
    )


def cached_row(xngin_session: Session, datasource_id: str) -> tables.DatasourceFieldsInspected:
    """Returns the only stored summary, detached so that it keeps its values when the stored row changes."""
    [row] = cached_rows(xngin_session, datasource_id)
    xngin_session.expunge(row)
    return row


def test_inspect_string_field_returns_exemplars(aclient: AdminAPIClient, xngin_session: Session, datasource_id):
    before = datetime.now(UTC)
    result = aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="str_col")
    assert set(result.response.json()) == {"summary"}
    row = cached_row(xngin_session, datasource_id)
    assert row.field_name == "str_col"
    assert row.data_type == DataType.CHARACTER_VARYING
    assert before <= row.response_last_updated <= datetime.now(UTC)
    assert result.data.summary == ExemplarsSummary(
        values=[
            FieldValueCount(value="b", count=2),
            FieldValueCount(value="a", count=1),
            FieldValueCount(value="c", count=1),
        ],
        truncated=False,
        approx_distinct=3,
    )


@pytest.mark.parametrize(
    ("field_name", "data_type", "expected_json"),
    [
        pytest.param("int_col", DataType.INTEGER, {"min": -3, "max": 10}, id="integer"),
        pytest.param("double_col", DataType.DOUBLE_PRECISION, {"min": -2.5, "max": 1.5}, id="double"),
        pytest.param("numeric_col", DataType.NUMERIC, {"min": -1.0, "max": 10.25}, id="numeric"),
        pytest.param(
            "bigint_col",
            DataType.BIGINT,
            {"min": "-9007199254740995", "max": "9007199254740993"},
            id="bigint_as_string",
        ),
        pytest.param("date_col", DataType.DATE, {"min": "2024-01-01", "max": "2024-03-01"}, id="date"),
        pytest.param(
            "ts_col",
            DataType.TIMESTAMP_WITHOUT_TIMEZONE,
            {"min": "2023-12-31T23:59:59", "max": "2024-02-01T00:00:30"},
            id="timestamp",
        ),
    ],
)
def test_inspect_extent_field(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id, field_name, data_type, expected_json
):
    result = aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name=field_name)
    assert cached_row(xngin_session, datasource_id).data_type == data_type
    # Compare the JSON itself: a bigint must arrive as a string, and an integer as an integer.
    summary_json = result.response.json()["summary"]
    assert summary_json == {"type": "extent", "null_count": 1, **expected_json}
    assert [type(summary_json["min"]), type(summary_json["max"])] == [
        type(expected_json["min"]),
        type(expected_json["max"]),
    ]
    assert isinstance(result.data.summary, ExtentSummary)


def test_inspect_boolean_field_is_stored_and_reused(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id, mocker
):
    first = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="bool_col"
    ).data
    assert first.summary == BooleanSummary(true_count=1, false_count=1, null_count=3)
    assert cached_row(xngin_session, datasource_id).data_type == DataType.BOOLEAN

    mocker.patch(
        "xngin.apiserver.routers.admin.admin_api.DwhSession.open", side_effect=AssertionError("DWH was contacted")
    )
    second = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="bool_col"
    ).data
    assert second == first


def test_inspect_high_cardinality_field_returns_no_values(aclient: AdminAPIClient, datasource_id, mocker):
    mocker.patch("xngin.apiserver.flags.INSPECT_FIELD_MAX_DISTINCT", 2)
    response = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="str_col"
    ).data
    assert response.summary == NoSummary(reason=NoSummaryReason.HIGH_CARDINALITY)


@pytest.mark.parametrize("field_name", ["str_col", "int_col"])
def test_inspect_field_of_empty_table(aclient: AdminAPIClient, datasource_id, field_name):
    response = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=EMPTY_TABLE, field_name=field_name
    ).data
    assert response.summary == NoSummary(reason=NoSummaryReason.EMPTY)


@pytest.mark.parametrize(
    ("field_name", "data_type"),
    [
        ("uuid_col", DataType.UUID),
        ("tstz_col", DataType.TIMESTAMP_WITH_TIMEZONE),
    ],
)
def test_inspect_unsupported_field_does_not_query_it(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id, dwh_statements, field_name, data_type
):
    response = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name=field_name
    ).data
    assert response.summary == NoSummary(reason=NoSummaryReason.UNSUPPORTED_TYPE)
    # The table is reflected, which names it only in bind parameters, but no statement reads the field.
    assert dwh_statements, "expected statements to be captured"
    assert not [s for s in dwh_statements if field_name in s]
    assert cached_row(xngin_session, datasource_id).data_type == data_type


def test_inspect_field_fresh_cache_skips_dwh(aclient: AdminAPIClient, datasource_id, mocker):
    first = aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="int_col")
    mocker.patch(
        "xngin.apiserver.routers.admin.admin_api.DwhSession.open", side_effect=AssertionError("DWH was contacted")
    )
    second = aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="int_col")
    assert second.data == first.data


def test_inspect_field_stale_cache_recomputes(aclient: AdminAPIClient, xngin_session: Session, datasource_id, mocker):
    first = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    stale = datetime.now(UTC) - timedelta(seconds=60)
    xngin_session.execute(
        update(tables.DatasourceFieldsInspected)
        .where(tables.DatasourceFieldsInspected.datasource_id == datasource_id)
        .values(response_last_updated=stale)
    )
    xngin_session.commit()
    mocker.patch("xngin.apiserver.flags.INSPECT_FIELD_CACHE_TTL_SECS", 30)

    second = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    assert second == first
    assert cached_row(xngin_session, datasource_id).response_last_updated > stale


def test_inspect_field_refresh_recomputes(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id, dwh_statements
):
    first = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    first_updated = cached_row(xngin_session, datasource_id).response_last_updated

    # The summary was just computed, so repeated refreshes do not query the warehouse.
    dwh_statements.clear()
    for _ in range(2):
        repeated = aclient.inspect_field_in_datasource(
            datasource_id=datasource_id, table_name=TABLE, field_name="int_col", refresh=True
        ).data
        assert repeated == first
    assert not summary_queries(dwh_statements)
    assert cached_row(xngin_session, datasource_id).response_last_updated == first_updated

    # Once the summary is old enough, a refresh recomputes it although it has not expired.
    minute_ago = datetime.now(UTC) - timedelta(seconds=61)
    xngin_session.execute(
        update(tables.DatasourceFieldsInspected)
        .where(tables.DatasourceFieldsInspected.datasource_id == datasource_id)
        .values(response_last_updated=minute_ago)
    )
    xngin_session.commit()
    aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="int_col")
    assert cached_row(xngin_session, datasource_id).response_last_updated == minute_ago
    second = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col", refresh=True
    ).data
    assert second == first
    assert cached_row(xngin_session, datasource_id).response_last_updated > first_updated


def test_inspect_field_timeout_returns_no_summary_and_is_reused_briefly(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id, mocker
):
    release = threading.Event()

    def stall(*_args, **_kwargs):
        release.wait()

    stalled = mocker.patch("xngin.apiserver.dwh.queries.summarize_field", side_effect=stall)
    mocker.patch("xngin.apiserver.flags.INSPECT_FIELD_TIMEOUT_SECS", 2)
    try:
        response = aclient.inspect_field_in_datasource(
            datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
        ).data
    finally:
        release.set()
    assert response.summary == NoSummary(reason=NoSummaryReason.TIMEOUT)
    assert cached_row(xngin_session, datasource_id).data_type is None

    # Within the timeout TTL, the timeout is returned without starting another warehouse query.
    again = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    assert again == response
    assert stalled.call_count == 1

    # Once it expires, the summary is computed again.
    mocker.stopall()
    mocker.patch("xngin.apiserver.flags.INSPECT_FIELD_TIMEOUT_CACHE_TTL_SECS", 0)
    recomputed = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    assert isinstance(recomputed.summary, ExtentSummary)


def test_inspect_field_timeout_while_reading_the_table_returns_no_summary(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id, mocker
):
    release = threading.Event()

    def stall(*_args, **_kwargs):
        release.wait()

    mocker.patch.object(DwhSession, "_inspect_table_blocking", stall)
    mocker.patch("xngin.apiserver.flags.INSPECT_FIELD_TIMEOUT_SECS", 2)
    try:
        response = aclient.inspect_field_in_datasource(
            datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
        ).data
    finally:
        release.set()
    assert response.summary == NoSummary(reason=NoSummaryReason.TIMEOUT)
    assert cached_row(xngin_session, datasource_id).data_type is None


def test_inspect_field_limits_each_query_to_the_time_left(aclient: AdminAPIClient, datasource_id, mocker):
    observed_ms = []

    def record_statement_timeout(session: Session, *_args, query_options, **_kwargs):
        for _ in range(2):
            assert query_options() == {}
            observed_ms.append(
                int(
                    session.execute(
                        text("SELECT setting FROM pg_settings WHERE name = 'statement_timeout'")
                    ).scalar_one()
                )
            )
            time.sleep(0.05)
        return NoSummary(reason=NoSummaryReason.EMPTY)

    mocker.patch("xngin.apiserver.dwh.queries.summarize_field", record_statement_timeout)
    mocker.patch("xngin.apiserver.flags.INSPECT_FIELD_TIMEOUT_SECS", 7)
    aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="int_col")
    first, second = observed_ms
    assert 0 < second < first <= 7000


def test_inspect_field_postgres_statement_timeout_returns_no_summary(aclient: AdminAPIClient, datasource_id, mocker):
    """A query that Postgres cancels for exceeding statement_timeout is reported like our own deadline."""

    def sleep(session: Session, *_args, **_kwargs):
        session.execute(text("SET LOCAL statement_timeout = 10"))
        session.execute(text("SELECT pg_sleep(5)"))

    mocker.patch("xngin.apiserver.dwh.queries.summarize_field", sleep)
    response = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    assert response.summary == NoSummary(reason=NoSummaryReason.TIMEOUT)


def test_inspect_unknown_field(aclient: AdminAPIClient, datasource_id):
    with expect_status_code(424, code_eq="dwh_column_not_found", message_contains="'nope' does not exist"):
        aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="nope")


def test_inspect_field_of_unknown_table(aclient: AdminAPIClient, datasource_id):
    with expect_status_code(424, code_eq="dwh_table_not_found"):
        aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name="nope", field_name="int_col")


def test_inspect_field_outside_organization_is_not_found(aclient_unpriv: AdminAPIClient, datasource_id):
    with expect_status_code(404, text="Datasource not found."):
        aclient_unpriv.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="int_col")


def test_inspect_field_of_nodwh_datasource(aclient: AdminAPIClient):
    org_id = aclient.create_organizations(body=CreateOrganizationRequest(name="nodwh inspect field")).data.id
    nodwh_ds_id = aclient.get_organization(organization_id=org_id).data.datasources[0].id
    aclient.update_datasource(datasource_id=nodwh_ds_id, body=UpdateDatasourceRequest(enable_field_summaries=True))
    with expect_status_code(400, text="Only remote datasources may be inspected."):
        aclient.inspect_field_in_datasource(datasource_id=nodwh_ds_id, table_name=TABLE, field_name="int_col")


def test_field_summaries_are_disabled_unless_enabled(aclient: AdminAPIClient, datasource_id):
    enabled = aclient.get_datasource(datasource_id=datasource_id).data
    assert enabled.enable_field_summaries is True

    created_id = aclient.create_datasource(
        body=CreateDatasourceRequest(
            organization_id=enabled.organization_id,
            name="unspecified",
            dsn=convert_dwh_to_create_api_dsn(
                Dsn.from_url(get_queries_test_uri().connect_url.render_as_string(hide_password=False))
            ),
        )
    ).data.id
    assert aclient.get_datasource(datasource_id=created_id).data.enable_field_summaries is False

    # An update that does not mention the setting leaves it unchanged.
    aclient.update_datasource(datasource_id=datasource_id, body=UpdateDatasourceRequest(name="renamed"))
    assert aclient.get_datasource(datasource_id=datasource_id).data.enable_field_summaries is True


def test_disabling_field_summaries_deletes_them_and_skips_dwh(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id, mocker
):
    aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="str_col")
    assert len(cached_rows(xngin_session, datasource_id)) == 1

    aclient.update_datasource(datasource_id=datasource_id, body=UpdateDatasourceRequest(enable_field_summaries=False))
    assert aclient.get_datasource(datasource_id=datasource_id).data.enable_field_summaries is False
    assert cached_rows(xngin_session, datasource_id) == []

    opened = mocker.patch("xngin.apiserver.routers.admin.admin_api.DwhSession.open")
    for refresh in (False, True):
        response = aclient.inspect_field_in_datasource(
            datasource_id=datasource_id, table_name=TABLE, field_name="str_col", refresh=refresh
        ).data
        assert response.summary == NoSummary(reason=NoSummaryReason.DISABLED)
    opened.assert_not_called()
    assert cached_rows(xngin_session, datasource_id) == []


def test_updating_datasource_invalidates_cached_fields(aclient: AdminAPIClient, xngin_session: Session, datasource_id):
    aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="int_col")
    assert len(cached_rows(xngin_session, datasource_id)) == 1

    aclient.update_datasource(datasource_id=datasource_id, body=UpdateDatasourceRequest(name="renamed"))
    assert cached_rows(xngin_session, datasource_id) == []


def test_deleting_datasource_deletes_cached_fields(xngin_session: Session, aclient: AdminAPIClient, datasource_id):
    aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="int_col")
    xngin_session.execute(sqlalchemy.delete(tables.Datasource).where(tables.Datasource.id == datasource_id))
    xngin_session.commit()
    assert cached_rows(xngin_session, datasource_id) == []


def test_inspect_field_with_nan_and_infinity_returns_null_bounds(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id, queries_dwh_engine
):
    nan_table = Table("test_field_summary_nan", MetaData(), Column("x", Double))
    nan_table.create(queries_dwh_engine)
    try:
        with queries_dwh_engine.begin() as conn:
            conn.execute(insert(nan_table), [{"x": 1.0}, {"x": math.nan}, {"x": -math.inf}])
        response = aclient.inspect_field_in_datasource(
            datasource_id=datasource_id, table_name=nan_table.name, field_name="x"
        ).data
    finally:
        nan_table.drop(queries_dwh_engine)
    # Postgres sorts NaN above every number, so the max is NaN and the min is -Infinity.
    assert response.summary == ExtentSummary(min=None, max=None, null_count=0)
    assert len(cached_rows(xngin_session, datasource_id)) == 1


def test_inspect_field_unreadable_cache_row_recomputes(aclient: AdminAPIClient, xngin_session: Session, datasource_id):
    first = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    xngin_session.execute(
        update(tables.DatasourceFieldsInspected)
        .where(tables.DatasourceFieldsInspected.datasource_id == datasource_id)
        .values(encrypted_response=json.dumps({"written_by": "an older release"}))
    )
    xngin_session.commit()
    first_updated = cached_row(xngin_session, datasource_id).response_last_updated

    second = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    assert second == first
    assert cached_row(xngin_session, datasource_id).response_last_updated > first_updated


def test_inspect_field_cutoff_change_recomputes(aclient: AdminAPIClient, xngin_session: Session, datasource_id, mocker):
    mocker.patch("xngin.apiserver.flags.INSPECT_FIELD_MAX_DISTINCT", 2)
    first = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="str_col"
    ).data
    assert first.summary == NoSummary(reason=NoSummaryReason.HIGH_CARDINALITY)
    assert len(cached_rows(xngin_session, datasource_id)) == 1

    mocker.patch("xngin.apiserver.flags.INSPECT_FIELD_MAX_DISTINCT", 3)
    second = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="str_col"
    ).data
    assert isinstance(second.summary, ExemplarsSummary)


def test_inspect_string_field_is_stored_encrypted_and_reused(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id, nacl_secrets, mocker
):
    first = aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="str_col")
    assert isinstance(first.data.summary, ExemplarsSummary)
    [row] = cached_rows(xngin_session, datasource_id)
    assert json.loads(row.encrypted_response.removeprefix(SERIALIZED_ENCRYPTED_VALUE_PREFIX))[0][0] == "nacl"
    # Spelled out because changing the encryption context makes every stored summary unreadable.
    aad = f'["field_summary","{datasource_id}","{TABLE}","str_col"]'
    decrypted = secretservice.get_symmetric().decrypt(row.encrypted_response, aad)
    assert json.loads(decrypted) == first.response.json()

    mocker.patch(
        "xngin.apiserver.routers.admin.admin_api.DwhSession.open", side_effect=AssertionError("DWH was contacted")
    )
    second = aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="str_col")
    assert second.data == first.data


def test_field_summary_aad_is_unambiguous():
    assert field_summary_aad("ds", 'a","b', "c") != field_summary_aad("ds", "a", 'b","c')
    assert field_summary_aad("ds", "a.b", "c") != field_summary_aad("ds", "a", "b.c")


@pytest.mark.parametrize("damage", ["other_key", "other_field", "malformed", "unknown_backend"])
def test_inspect_field_undecryptable_cache_row_recomputes(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id, nacl_secrets, dwh_statements, damage: str
):
    first = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    [row] = cached_rows(xngin_session, datasource_id)
    match damage:
        case "other_key":
            nacl_secrets()
        case "other_field":
            # Ciphertext moved from another field must not be accepted, although the key is right.
            aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="str_col")
            other = xngin_session.get_one(tables.DatasourceFieldsInspected, (datasource_id, TABLE, "str_col"))
            row.encrypted_response = other.encrypted_response
        case "malformed":
            row.encrypted_response = f"{SERIALIZED_ENCRYPTED_VALUE_PREFIX}not json"
        case "unknown_backend":
            row.encrypted_response = f'{SERIALIZED_ENCRYPTED_VALUE_PREFIX}[["retired","AAAA"]]'
        case _:
            pytest.fail(f"unexpected damage: {damage}")
    xngin_session.commit()
    dwh_statements.clear()

    second = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    assert second == first
    assert summary_queries(dwh_statements), "expected the summary to be recomputed"
    # The unreadable row was replaced, so the next request reuses the new one.
    dwh_statements.clear()
    third = aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="int_col")
    assert third.data == second
    assert not summary_queries(dwh_statements)


def test_inspect_field_returns_the_summary_when_it_cannot_be_encrypted(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id, mocker
):
    mocker.patch.object(secretservice.SecretService, "encrypt", side_effect=RuntimeError("KMS is unavailable"))
    response = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    assert isinstance(response.summary, ExtentSummary)
    assert cached_rows(xngin_session, datasource_id) == []


def test_reinspecting_table_deletes_summaries_whose_type_changed(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id
):
    for field_name in ("int_col", "date_col"):
        aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name=field_name)
    # Simulate int_col having been a bigint when its summary was computed.
    stale = xngin_session.get(tables.DatasourceFieldsInspected, (datasource_id, TABLE, "int_col"))
    assert stale is not None
    stale.data_type = DataType.BIGINT
    xngin_session.commit()

    aclient.inspect_table_in_datasource(datasource_id=datasource_id, table_name=TABLE, refresh=True)
    assert [row.field_name for row in cached_rows(xngin_session, datasource_id)] == ["date_col"]


def test_reinspecting_table_deletes_summaries_without_a_type(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id
):
    """A summary that timed out has no type. It is deleted even if its field is gone, which also has no type."""
    aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="int_col")
    [row] = cached_rows(xngin_session, datasource_id)
    row.data_type = None
    row.field_name = "dropped_col"
    xngin_session.commit()

    aclient.inspect_table_in_datasource(datasource_id=datasource_id, table_name=TABLE, refresh=True)
    assert cached_rows(xngin_session, datasource_id) == []


def test_inspect_field_releases_app_database_transaction_during_warehouse_work(
    aclient: AdminAPIClient, datasource_id, mocker
):
    summarize = queries.summarize_field
    idle_in_transaction = []

    def count_idle_in_transaction(*args, **kwargs):
        with database.get_engine().connect() as conn:
            idle_in_transaction.append(
                conn.execute(
                    text(
                        "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
                        "AND state = 'idle in transaction' AND pid <> pg_backend_pid()"
                    )
                ).scalar_one()
            )
        return summarize(*args, **kwargs)

    mocker.patch("xngin.apiserver.dwh.queries.summarize_field", count_idle_in_transaction)
    aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="int_col")
    assert idle_in_transaction == [0]


def test_inspect_field_with_a_slash_in_its_name(aclient: AdminAPIClient, datasource_id, queries_dwh_engine):
    table = Table("test_field_summary_slash", MetaData(), Column("Yes/No", String))
    table.create(queries_dwh_engine)
    try:
        with queries_dwh_engine.begin() as conn:
            conn.execute(insert(table), [{"Yes/No": "Yes"}])
        for field_name in ("Yes/No", "Yes%2FNo"):
            response = aclient.inspect_field_in_datasource(
                datasource_id=datasource_id, table_name=table.name, field_name=field_name
            ).data
            assert response.summary == ExemplarsSummary(
                values=[FieldValueCount(value="Yes", count=1)], truncated=False, approx_distinct=1
            )
    finally:
        table.drop(queries_dwh_engine)


def test_inspect_field_with_dates_python_cannot_represent_returns_null_bounds(
    aclient: AdminAPIClient, datasource_id, queries_dwh_engine
):
    table = Table(
        "test_field_summary_infinity",
        MetaData(),
        Column("valid_to", DateTime),
        Column("born", Date),
        Column("ordinary", Date),
    )
    table.create(queries_dwh_engine)
    try:
        with queries_dwh_engine.begin() as conn:
            conn.execute(
                text(
                    f"INSERT INTO {table.name} VALUES ('2024-01-01', '0044-03-15 BC', '2024-01-01'), "
                    "('infinity', '2024-01-01', '9999-12-31')"
                )
            )
        summaries = {
            field_name: aclient.inspect_field_in_datasource(
                datasource_id=datasource_id, table_name=table.name, field_name=field_name
            ).data.summary
            for field_name in ("valid_to", "born", "ordinary")
        }
    finally:
        table.drop(queries_dwh_engine)
    assert summaries == {
        "valid_to": ExtentSummary(min="2024-01-01T00:00:00", max=None, null_count=0),
        "born": ExtentSummary(min=None, max="2024-01-01", null_count=0),
        "ordinary": ExtentSummary(min="2024-01-01", max="9999-12-31", null_count=0),
    }


@pytest.mark.parametrize("change", ["dsn", "disable", "delete"])
def test_inspect_field_does_not_store_a_summary_when_the_datasource_changed_meanwhile(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id, mocker, change: str
):
    summarize = queries.summarize_field

    def change_datasource_then_summarize(*args, **kwargs):
        datasource = xngin_session.get_one(tables.Datasource, datasource_id)
        match change:
            case "dsn":
                config = datasource.get_config()
                assert isinstance(config.dwh, Dsn)
                config.dwh = config.dwh.model_copy(update={"host": "other.example.com"})
                datasource.set_config(config)
            case "disable":
                datasource.enable_field_summaries = False
            case "delete":
                xngin_session.delete(datasource)
            case _:
                pytest.fail(f"unexpected change: {change}")
        xngin_session.commit()
        return summarize(*args, **kwargs)

    mocker.patch("xngin.apiserver.dwh.queries.summarize_field", change_datasource_then_summarize)
    response = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    assert isinstance(response.summary, ExtentSummary)
    assert cached_rows(xngin_session, datasource_id) == []


def test_inspect_field_timeout_while_connecting_is_an_error_and_is_not_stored(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id, mocker
):
    release = threading.Event()

    def stall(*_args, **_kwargs):
        release.wait()

    # Stall the driver itself, which connects only once a connection is needed.
    mocker.patch("psycopg.connect", side_effect=stall)
    mocker.patch("psycopg.Connection.connect", side_effect=stall)
    mocker.patch("xngin.apiserver.flags.INSPECT_FIELD_TIMEOUT_SECS", 2)
    try:
        with expect_status_code(424, code_eq="dwh_timeout", message_contains="connectivity check"):
            aclient.inspect_field_in_datasource(datasource_id=datasource_id, table_name=TABLE, field_name="int_col")
    finally:
        release.set()
        mocker.stopall()
    assert cached_rows(xngin_session, datasource_id) == []


def test_inspect_field_timeout_keeps_an_earlier_summary_until_it_expires(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id, mocker
):
    first = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    stored = cached_row(xngin_session, datasource_id)
    mocker.patch("xngin.apiserver.flags.INSPECT_FIELD_MIN_REFRESH_SECS", 0)
    summarize = mocker.patch(
        "xngin.apiserver.dwh.queries.summarize_field", side_effect=DwhTimeoutError("canceled by the warehouse")
    )

    refreshed = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col", refresh=True
    ).data
    assert summarize.call_count == 1
    assert refreshed == first
    assert cached_row(xngin_session, datasource_id).response_last_updated == stored.response_last_updated

    mocker.patch("xngin.apiserver.flags.INSPECT_FIELD_CACHE_TTL_SECS", 0)
    expired = aclient.inspect_field_in_datasource(
        datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
    ).data
    assert expired.summary == NoSummary(reason=NoSummaryReason.TIMEOUT)
    assert cached_row(xngin_session, datasource_id).response_last_updated > stored.response_last_updated


def test_inspect_field_over_the_scan_limit_returns_too_large_and_is_reused(
    aclient: AdminAPIClient, xngin_session: Session, datasource_id, mocker
):
    summarize = mocker.patch(
        "xngin.apiserver.dwh.queries.summarize_field", side_effect=DwhBytesBilledLimitError("too much data")
    )
    for _ in range(2):
        response = aclient.inspect_field_in_datasource(
            datasource_id=datasource_id, table_name=TABLE, field_name="int_col"
        ).data
        assert response.summary == NoSummary(reason=NoSummaryReason.TOO_LARGE)
    assert summarize.call_count == 1
    assert cached_row(xngin_session, datasource_id).data_type is None
