import threading
import time

import pytest
import sqlalchemy
from google.cloud import bigquery
from sqlalchemy import text

from xngin.apiserver import flags
from xngin.apiserver.dwh import dwh_session, query_constructors
from xngin.apiserver.dwh.dwh_errors import HINT_CHECK_SEARCH_PATH
from xngin.apiserver.dwh.dwh_session import DwhSession
from xngin.apiserver.exceptions_common import (
    CannotFindTableError,
    DwhConfigurationError,
    DwhPermissionDeniedError,
    DwhTimeoutError,
    LateValidationError,
)
from xngin.apiserver.routers.common_api_types import Filter, Relation
from xngin.apiserver.settings import BqDsn, Dsn, GcpServiceAccountFile
from xngin.apiserver.testing.testing_dwh_def import TESTING_DWH_TABLE_NAME
from xngin.ops.threads import timeout_thread


@pytest.fixture(name="dwh_config")
def fixture_dwh_config(testing_datasource):
    return testing_datasource.ds.get_config().dwh


def test_on_worker_can_query_the_warehouse_session(dwh_config):
    with DwhSession.open(dwh_config) as dwh:
        assert dwh._on_worker("select 1", lambda: dwh._session.execute(text("SELECT 1")).scalar_one()) == 1


def test_all_warehouse_calls_run_on_one_helper_thread(dwh_config):
    """The block reuses one warehouse Session, which is only safe if every call shares one thread."""
    with DwhSession.open(dwh_config) as dwh:
        idents = {dwh._on_worker("get_ident", threading.get_ident) for _ in range(3)}
    assert len(idents) == 1
    assert idents != {threading.get_ident()}


def test_the_deadline_covers_the_whole_block(dwh_config, mocker):
    release = threading.Event()

    def stall(*_args, **_kwargs):
        release.wait()

    mocker.patch.object(DwhSession, "_inspect_table_blocking", stall)
    try:
        with (
            pytest.raises(DwhTimeoutError, match=r"did not finish inspecting a table within 0\.05s"),
            DwhSession.open(dwh_config, timeout=0.05) as dwh,
        ):
            dwh.inspect_table("dwh")
    finally:
        release.set()


def test_a_timed_out_block_does_not_close_the_session_on_the_callers_thread(dwh_config, mocker):
    """Closing a Session while the abandoned call is still using it is the hazard this class removes."""
    release = threading.Event()
    closed_on = threading.Event()
    closed_by: list[int] = []
    real_exit = DwhSession._close_blocking

    def record_exit(self):
        closed_by.append(threading.get_ident())
        real_exit(self)
        closed_on.set()

    def stall(*_args, **_kwargs):
        release.wait()

    mocker.patch.object(DwhSession, "_inspect_table_blocking", stall)
    mocker.patch.object(DwhSession, "_close_blocking", record_exit)
    try:
        with pytest.raises(DwhTimeoutError), DwhSession.open(dwh_config, timeout=0.05) as dwh:
            dwh.inspect_table("dwh")
        # The block has exited, but the close is queued behind the call we gave up on.
        assert not closed_on.is_set()
    finally:
        release.set()
    assert closed_on.wait(timeout=10)
    assert closed_by != [threading.get_ident()]


def test_a_clean_block_does_not_wait_for_the_warehouse_session_to_close(dwh_config, mocker):
    release = threading.Event()
    close_started = threading.Event()
    closed = threading.Event()
    real_exit = DwhSession._close_blocking

    def record_exit(self):
        close_started.set()
        release.wait()
        real_exit(self)
        closed.set()

    mocker.patch.object(DwhSession, "_close_blocking", record_exit)
    started_at = time.monotonic()
    try:
        with DwhSession.open(dwh_config) as dwh:
            dwh.inspect_table("dwh")
        assert time.monotonic() - started_at < 1.0
        assert close_started.wait(timeout=10)
        assert not closed.is_set()
    finally:
        release.set()
    assert closed.wait(timeout=10)


def test_connecting_is_bounded(dwh_config, mocker):
    """_create_engine resolves DNS synchronously, so entering has to be under the deadline too."""
    release = threading.Event()
    closed = threading.Event()
    real_connect = DwhSession._connect_blocking
    real_close = DwhSession._close_blocking

    def stall(self):
        release.wait()
        real_connect(self)

    def record_close(self):
        real_close(self)
        closed.set()

    mocker.patch.object(DwhSession, "_connect_blocking", stall)
    mocker.patch.object(DwhSession, "_close_blocking", record_close)
    try:
        with (
            pytest.raises(DwhTimeoutError, match=r"did not finish connecting within 0\.05s"),
            DwhSession.open(dwh_config, timeout=0.05),
        ):
            pass
        assert not closed.is_set()
    finally:
        release.set()
    assert closed.wait(timeout=10)


def test_a_later_block_works_after_one_times_out(dwh_config, mocker):
    """A timed-out block must not leave anything behind that poisons the next one."""
    release = threading.Event()

    def stall(*_args, **_kwargs):
        release.wait()

    patched = mocker.patch.object(DwhSession, "_inspect_table_blocking", stall)
    try:
        with pytest.raises(DwhTimeoutError), DwhSession.open(dwh_config, timeout=0.05) as dwh:
            dwh.inspect_table("dwh")
    finally:
        release.set()
    mocker.stop(patched)
    with DwhSession.open(dwh_config) as dwh:
        assert dwh.inspect_table("dwh") is not None


def test_a_table_is_reflected_once_per_block(dwh_config, mocker):
    """Callers validate against a table and then query it, and the query inspects the table again."""
    reflect = mocker.spy(DwhSession, "_reflect_table_blocking")
    with DwhSession.open(dwh_config) as dwh:
        first = dwh.inspect_table(TESTING_DWH_TABLE_NAME)
        assert dwh.inspect_table(TESTING_DWH_TABLE_NAME) is first
        result = dwh.get_participants(TESTING_DWH_TABLE_NAME, select_columns={"id"}, filters=[], n=1)
        assert result.sa_table is first
    assert reflect.call_count == 1

    # A Table belongs to the connection it was reflected over, so the next block reflects again.
    with DwhSession.open(dwh_config) as dwh:
        assert dwh.inspect_table(TESTING_DWH_TABLE_NAME) is not first
    assert reflect.call_count == 2


# The table has more ids than MAX_ELIGIBLE_CLUSTERS, so tests using id as the cluster key sample from a subset.
FIRST_1000_IDS = Filter(field_name="id", relation=Relation.BETWEEN, value=[1, 1000])


def test_the_same_seed_samples_the_same_clusters(dwh_config):
    def sample(random_state: int) -> list[int]:
        with DwhSession.open(dwh_config) as dwh:
            result = dwh.get_clusters_of_participants(
                TESTING_DWH_TABLE_NAME,
                select_columns={"id"},
                filters=[FIRST_1000_IDS],
                desired_n_clusters=5,
                cluster_key="id",
                random_state=random_state,
            )
        return sorted(row.id for row in result.participants)

    first = sample(42)
    assert len(first) == 5
    assert sample(42) == first
    assert sample(7) != first


def test_sampling_clusters_splits_the_cluster_ids_into_batches(dwh_config, mocker):
    def sample() -> list[int]:
        with DwhSession.open(dwh_config) as dwh:
            result = dwh.get_clusters_of_participants(
                TESTING_DWH_TABLE_NAME,
                select_columns={"id"},
                filters=[FIRST_1000_IDS],
                desired_n_clusters=5,
                cluster_key="id",
                random_state=42,
            )
        return sorted(row.id for row in result.participants)

    unbatched = sample()
    mocker.patch.object(dwh_session, "CLUSTER_ID_BATCH_SIZE", 2)
    compose = mocker.spy(query_constructors, "compose_cluster_members_query")

    assert sample() == unbatched
    assert [len(call.args[4]) for call in compose.call_args_list] == [2, 2, 1]


def test_sampling_clusters_fails_when_too_many_clusters_are_eligible(dwh_config, mocker):
    mocker.patch.object(dwh_session, "MAX_ELIGIBLE_CLUSTERS", 3)
    with (
        pytest.raises(LateValidationError, match="cluster_key 'id' has more than 3 distinct values"),
        DwhSession.open(dwh_config) as dwh,
    ):
        dwh.get_clusters_of_participants(
            TESTING_DWH_TABLE_NAME,
            select_columns={"id"},
            filters=[],
            desired_n_clusters=1,
            cluster_key="id",
            random_state=42,
        )


def test_sampling_clusters_allows_exactly_the_maximum_number_of_eligible_clusters(dwh_config, mocker):
    mocker.patch.object(dwh_session, "MAX_ELIGIBLE_CLUSTERS", 3)
    with DwhSession.open(dwh_config) as dwh:
        some_rows = dwh.get_participants(TESTING_DWH_TABLE_NAME, select_columns={"id"}, filters=[], n=3).participants
        three_ids = [row.id for row in some_rows]
        result = dwh.get_clusters_of_participants(
            TESTING_DWH_TABLE_NAME,
            select_columns={"id"},
            filters=[Filter(field_name="id", relation=Relation.INCLUDES, value=three_ids)],
            desired_n_clusters=3,
            cluster_key="id",
            random_state=42,
        )
    assert sorted(row.id for row in result.participants) == sorted(three_ids)


def test_sampling_clusters_when_none_are_eligible_returns_no_participants(dwh_config):
    with DwhSession.open(dwh_config) as dwh:
        result = dwh.get_clusters_of_participants(
            TESTING_DWH_TABLE_NAME,
            select_columns={"id"},
            filters=[Filter(field_name="id", relation=Relation.INCLUDES, value=[-1])],
            desired_n_clusters=5,
            cluster_key="id",
            random_state=42,
        )
    assert result.participants == []


def test_inspecting_a_missing_table_names_only_that_table(dwh_config, mocker):
    """The error must not list the warehouse's other tables.

    Building that list reflects every table's schema, which puts customer
    table names into logs and Sentry titles.
    """
    reflect = mocker.patch.object(sqlalchemy.MetaData, "reflect")
    with DwhSession.open(dwh_config) as dwh, pytest.raises(CannotFindTableError) as excinfo:
        dwh.inspect_table("no_such_table")
    assert (
        str(excinfo.value)
        == "The table 'no_such_table' does not exist. Check the table name, and the tables in the database, "
        "and try again."
    )

    assert TESTING_DWH_TABLE_NAME not in str(excinfo.value)
    reflect.assert_not_called()


@pytest.mark.parametrize(("environment", "shows_parameters"), [("dev", True), ("production", False)])
def test_bind_parameters_appear_in_exception_text_only_in_dev(dwh_config, monkeypatch, environment, shows_parameters):
    monkeypatch.setenv("ENVIRONMENT", environment)
    with DwhSession.open(dwh_config) as dwh, pytest.raises(sqlalchemy.exc.DBAPIError) as excinfo:
        dwh._on_worker(
            "failing query",
            lambda: dwh._session.execute(text("SELECT CAST(:a AS text), 1 / 0"), {"a": "SECRET_VALUE"}),
        )
    assert ("SECRET_VALUE" in str(excinfo.value)) is shows_parameters


def test_a_warehouse_error_is_classified_and_keeps_its_cause(dwh_config):
    with DwhSession.open(dwh_config) as dwh, pytest.raises(CannotFindTableError) as excinfo:
        dwh._on_worker("select", lambda: dwh._session.execute(text("SELECT 1 FROM no_such_table_xyz")))
    assert excinfo.value.table_name == "no_such_table_xyz"
    assert isinstance(excinfo.value.__cause__, sqlalchemy.exc.ProgrammingError)


def test_inspecting_a_missing_table_from_the_cursor_names_that_table(dwh_config):
    """The cursor path (Redshift) runs a SELECT, so a missing table is a ProgrammingError, not NoSuchTableError."""
    with DwhSession.open(dwh_config) as dwh, pytest.raises(CannotFindTableError) as excinfo:
        dwh.inspect_table("no_such_table_xyz", use_sa_autoload=False)
    assert excinfo.value.table_name == "no_such_table_xyz"
    assert isinstance(excinfo.value.__cause__, sqlalchemy.exc.ProgrammingError)


def test_an_exception_that_is_not_the_warehouses_doing_propagates_unchanged(dwh_config):
    """Our own bugs must stay visible as 500s rather than being dressed up as warehouse failures."""
    with DwhSession.open(dwh_config) as dwh, pytest.raises(ZeroDivisionError):
        dwh._on_worker("dividing by zero", lambda: 1 / 0)


def test_check_table_readable_succeeds_for_a_role_with_select(dwh_config):
    with DwhSession.open(dwh_config) as dwh:
        dwh.check_table_readable(TESTING_DWH_TABLE_NAME)


def test_check_table_readable_reports_a_missing_table(dwh_config):
    with DwhSession.open(dwh_config) as dwh, pytest.raises(CannotFindTableError) as excinfo:
        dwh.check_table_readable("no_such_table_xyz")
    assert excinfo.value.table_name == "no_such_table_xyz"


@pytest.mark.parametrize("use_sa_autoload", [True, False])
def test_inspect_table_reports_a_role_without_select(restricted_dsn: Dsn, use_sa_autoload: bool):
    """The role may read the table's definition but not its rows, so reflection alone would succeed."""
    with DwhSession.open(restricted_dsn) as dwh:
        dwh.inspect_table(TESTING_DWH_TABLE_NAME, use_sa_autoload=True, check_readable=False)
        with pytest.raises(DwhPermissionDeniedError) as excinfo:
            dwh.inspect_table(TESTING_DWH_TABLE_NAME, use_sa_autoload=use_sa_autoload)
    assert excinfo.value.table_name == TESTING_DWH_TABLE_NAME


@pytest.mark.parametrize("use_sa_autoload", [True, False])
def test_inspect_table_reads_from_the_table_once_per_session(dwh_config, use_sa_autoload: bool):
    """Inspecting from a cursor already selects from the table, so only reflection needs the probe after it."""
    selects: list[str] = []

    def record(_conn, _cursor, statement: str, *_args):
        if statement.startswith("SELECT") and " LIMIT " in statement and TESTING_DWH_TABLE_NAME in statement:
            selects.append(statement)

    sqlalchemy.event.listen(sqlalchemy.engine.Engine, "before_cursor_execute", record)
    try:
        with DwhSession.open(dwh_config) as dwh:
            dwh.inspect_table(TESTING_DWH_TABLE_NAME, use_sa_autoload=use_sa_autoload)
            dwh.inspect_table(TESTING_DWH_TABLE_NAME, use_sa_autoload=use_sa_autoload)
    finally:
        sqlalchemy.event.remove(sqlalchemy.engine.Engine, "before_cursor_execute", record)
    assert len(selects) == 1


def _admin_dsn(search_path: str, driver: str = "postgresql+psycopg") -> Dsn:
    dsn: Dsn = Dsn.from_url(flags.XNGIN_DEVDWH_DSN)
    return dsn.model_copy(update={"search_path": search_path, "driver": driver})


def test_search_path_resolves_tables_in_another_schema(dwh_schema: str):
    with DwhSession.open(_admin_dsn(dwh_schema)) as dwh:
        assert "participants" in dwh.list_tables()
        assert {c.name for c in dwh.inspect_table("participants").columns} == {"id", "is_engaged"}
        dwh.check_table_readable("participants")
        count = dwh._on_worker(
            "query", lambda: dwh._session.execute(text("SELECT count(*) FROM participants")).scalar_one()
        )
    assert count == 2


def test_a_malformed_search_path_is_reported():
    with (
        DwhSession.open(_admin_dsn('public"; DROP TABLE users; --')) as dwh,
        pytest.raises(DwhConfigurationError) as excinfo,
    ):
        dwh.connectivity_check()
    assert isinstance(excinfo.value.__cause__, sqlalchemy.exc.DataError)
    assert excinfo.value.hint == HINT_CHECK_SEARCH_PATH
    assert excinfo.value.dwh_message is not None
    assert "search_path" in excinfo.value.dwh_message


def test_a_grant_hint_uses_a_schema_placeholder_even_with_a_single_search_path_schema(
    restricted_dsn: Dsn, dwh_schema: str
):
    restricted = restricted_dsn.model_copy(update={"search_path": dwh_schema})
    admin = sqlalchemy.create_engine(Dsn.from_url(flags.XNGIN_DEVDWH_DSN).to_sqlalchemy_url())
    try:
        with admin.begin() as conn:
            conn.execute(text(f"GRANT USAGE ON SCHEMA {dwh_schema} TO {restricted.user}"))
    finally:
        admin.dispose()
    with DwhSession.open(restricted) as dwh, pytest.raises(DwhPermissionDeniedError) as excinfo:
        dwh.check_table_readable("participants")
    assert excinfo.value.table_name == "participants"
    assert excinfo.value.hint_command == f"GRANT SELECT ON <schema>.participants TO {restricted.user};"


def test_bigquery_queries_get_the_time_left_as_job_timeout_and_a_bytes_billed_cap():
    dsn = BqDsn(
        driver="bigquery",
        project_id="my-project",
        dataset_id="my_dataset",
        credentials=GcpServiceAccountFile(type="serviceaccountfile", path="/dev/null"),
    )
    with timeout_thread(seconds=5, name="test") as deadline:
        # Not connected: BigQuery's options are built without touching the warehouse.
        options = DwhSession(dsn, deadline, 5)._limit_next_query_blocking(12345)
    job_config = options["job_config"]
    assert isinstance(job_config, bigquery.QueryJobConfig)
    # The client library returns job_timeout_ms as it serializes it, a string.
    assert 0 < int(job_config.job_timeout_ms) <= 5000
    assert job_config.maximum_bytes_billed == 12345
