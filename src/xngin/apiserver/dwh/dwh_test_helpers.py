from dataclasses import dataclass
from datetime import date, datetime
from typing import NamedTuple

import pytest
from sqlalchemy import Engine, Table, create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, Session, mapped_column
from sqlalchemy.types import Boolean, Date, DateTime, Float, Integer, String

from xngin.apiserver.certs import get_amazon_trust_ca_bundle_path
from xngin.apiserver.dwh.dwh_utils import extra_engine_setup, pg_quote
from xngin.apiserver.settings import SA_LOGGER_NAME_FOR_DWH
from xngin.apiserver.testing.helpers import DbType, get_queries_test_uri
from xngin.apiserver.testing.pg_helpers import create_empty_test_database_pg, with_name_suffix


class Base(DeclarativeBase):
    @classmethod
    def get_table(cls) -> Table:
        """Helper to return a sqlalchemy.schema.Table."""
        table = Base.metadata.tables.get(cls.__tablename__)
        assert table is not None
        return table


class SampleNullableTable(Base):
    __tablename__ = "test_nullable_table"

    id = mapped_column(Integer, primary_key=True, autoincrement=False)
    bool_col = mapped_column(Boolean, nullable=True)
    int_col = mapped_column(Integer, nullable=True)
    float_col = mapped_column(Float, nullable=True)
    string_col = mapped_column(String, nullable=True)
    datetime_col = mapped_column(DateTime, nullable=True)
    date_col = mapped_column(Date, nullable=True)


@dataclass
class NullableRow:
    id: int
    bool_col: bool | None
    int_col: int | None
    float_col: float | None
    string_col: str | None
    datetime_col: datetime | None
    date_col: date | None


ROW_10 = NullableRow(
    id=10,
    bool_col=None,
    int_col=None,
    float_col=1.01,
    string_col="10",
    datetime_col=datetime(2025, 1, 1, 0, 0),
    date_col=date(2025, 1, 1),
)
ROW_20 = NullableRow(
    id=20,
    bool_col=True,
    int_col=1,
    float_col=2.02,
    string_col=None,
    datetime_col=datetime.fromisoformat("2025-01-02"),
    date_col=date(2025, 1, 2),
)
ROW_30 = NullableRow(
    id=30,
    bool_col=False,
    int_col=3,
    float_col=None,
    string_col="30",
    datetime_col=None,
    date_col=None,
)
SAMPLE_NULLABLE_TABLE_ROWS = [
    ROW_10,
    ROW_20,
    ROW_30,
]


class SampleTable(Base):
    __tablename__ = "test_table"

    id = mapped_column(Integer, primary_key=True, autoincrement=False)
    int_col = mapped_column(Integer, nullable=False)
    float_col = mapped_column(Float, nullable=False)
    bool_col = mapped_column(Boolean, nullable=False)
    string_col = mapped_column(String, nullable=False)
    experiment_ids = mapped_column(String, nullable=False)


class SampleClusteredTable(Base):
    __tablename__ = "test_clustered_table"

    id = mapped_column(Integer, primary_key=True, autoincrement=False)
    cluster_key = mapped_column(String, nullable=False)
    int_col = mapped_column(Integer, nullable=False)


class SampleTables(NamedTuple):
    sample_table: Table
    sample_nullable_table: Table
    sample_clustered_table: Table


@dataclass
class Row:
    id: int
    int_col: int
    float_col: float
    bool_col: bool
    string_col: str
    experiment_ids: str


ROW_100 = Row(
    id=100,
    int_col=42,
    float_col=3.14,
    bool_col=True,
    string_col="hello",
    experiment_ids="a",
)
ROW_200 = Row(
    id=200,
    int_col=-17,
    float_col=2.718,
    bool_col=False,
    string_col="world",
    experiment_ids="a,B",
)
ROW_300 = Row(
    id=300,
    int_col=100,
    float_col=1.618,
    bool_col=True,
    string_col="goodbye",
    experiment_ids="A,b,c",
)
SAMPLE_TABLE_ROWS = [
    ROW_100,
    ROW_200,
    ROW_300,
]


@dataclass
class ClusteredRow:
    id: int
    cluster_key: str
    int_col: int


SAMPLE_CLUSTERED_TABLE_ROWS = [
    ClusteredRow(id=1, cluster_key="a", int_col=10),
    ClusteredRow(id=2, cluster_key="a", int_col=20),
    ClusteredRow(id=3, cluster_key="b", int_col=30),
    ClusteredRow(id=4, cluster_key="b", int_col=40),
    ClusteredRow(id=5, cluster_key="b", int_col=50),
    ClusteredRow(id=6, cluster_key="c", int_col=60),
    ClusteredRow(id=7, cluster_key="d", int_col=70),
    ClusteredRow(id=8, cluster_key="d", int_col=80),
    ClusteredRow(id=9, cluster_key="d", int_col=90),
    ClusteredRow(id=10, cluster_key="d", int_col=100),
]


@dataclass
class Case:
    filters: list
    matches: list[Row | NullableRow]
    desired_n: int = 3

    def __str__(self):
        return " and ".join([f"{f.field_name} {f.relation.name} {f.value}" for f in self.filters])


def _use_schema(engine: Engine, schema: str):
    """Makes every connection of engine resolve unqualified table names in schema."""

    @event.listens_for(engine, "connect", insert=True)
    def set_search_path(dbapi_connection, _connection_record):
        # Autocommit keeps the setting when the pool rolls the connection back.
        existing_autocommit = dbapi_connection.autocommit
        dbapi_connection.autocommit = True
        try:
            with dbapi_connection.cursor() as cursor:
                cursor.execute(f"SET search_path TO {pg_quote(schema)}")
        finally:
            dbapi_connection.autocommit = existing_autocommit


@pytest.fixture(name="queries_dwh_engine", scope="module")
def fixture_queries_dwh_engine():
    """Yield a SQLAlchemy engine for DWH query tests.

    Redshift is unique: A Redshift is one database for every run and worker, so its tables are created in a schema of
    their own, which is dropped afterwards.
    """
    test_db = get_queries_test_uri()
    if test_db.db_type == DbType.PG:
        create_empty_test_database_pg(test_db.connect_url)

    engine = create_engine(
        test_db.connect_url,
        logging_name=SA_LOGGER_NAME_FOR_DWH,
        execution_options={"logging_token": "dwh"},
        # Redshift connections verify the server against Amazon's CA bundle, as data sources do (see
        # Dsn.to_sqlalchemy_url), rather than whatever ~/.postgresql/root.crt holds.
        connect_args={"sslrootcert": get_amazon_trust_ca_bundle_path()} if test_db.db_type == DbType.RS else {},
    )
    extra_engine_setup(engine)
    # Redshift stores the schema's name in lowercase.
    schema = with_name_suffix("queries").lower() if test_db.db_type == DbType.RS else None
    try:
        if schema:
            with engine.begin() as conn:
                conn.execute(text(f"CREATE SCHEMA {pg_quote(schema)}"))
            engine.dispose()
            _use_schema(engine, schema)
        yield engine
    finally:
        if schema:
            with engine.begin() as conn:
                conn.execute(text(f"DROP SCHEMA IF EXISTS {pg_quote(schema)} CASCADE"))
        engine.dispose()


@pytest.fixture(name="shared_sample_tables", scope="module")
def fixture_shared_sample_tables(queries_dwh_engine):
    """Create and populate SampleTable and SampleNullableTable."""
    Base.metadata.drop_all(queries_dwh_engine)
    Base.metadata.create_all(queries_dwh_engine)
    with Session(queries_dwh_engine) as session:
        for row in SAMPLE_TABLE_ROWS:
            session.add(SampleTable(**row.__dict__))
        for nullable_row in SAMPLE_NULLABLE_TABLE_ROWS:
            session.add(SampleNullableTable(**nullable_row.__dict__))
        for clustered_row in SAMPLE_CLUSTERED_TABLE_ROWS:
            session.add(SampleClusteredTable(**clustered_row.__dict__))
        session.commit()

    try:
        yield SampleTables(SampleTable.get_table(), SampleNullableTable.get_table(), SampleClusteredTable.get_table())
    finally:
        Base.metadata.drop_all(queries_dwh_engine)


@pytest.fixture(name="queries_dwh_session")
def fixture_queries_dwh_session(queries_dwh_engine):
    with Session(queries_dwh_engine) as session:
        yield session
