"""`create-database`, `drop-database` and `drop-leftover-schemas` commands, and the database creation helper other
commands share."""

import contextlib
from collections.abc import Generator
from datetime import UTC, datetime
from typing import Annotated

import psycopg
import psycopg.conninfo
import psycopg2
import psycopg2.sql
import sqlalchemy
import typer

from xngin.apiserver.dwh import dwh_utils
from xngin.cli.common import CLI_DB_APPLICATION_NAME, cli_engine, console, fail

# CREATE DATABASE and DROP DATABASE cannot run against the database they operate on, so they are issued against a
# database that reliably exists: "postgres" on Postgres, and "dev" on Redshift, which has no "postgres" database.
POSTGRES_MAINTENANCE_DATABASE = "postgres"
REDSHIFT_MAINTENANCE_DATABASE = "dev"

DsnOption = Annotated[
    str,
    typer.Option(
        envvar="XNGIN_LOCALPG_DSN",
        help="libpq connection URI of the Postgres server to modify. The database named in the URI is ignored; "
        f'the connection is made to the "{POSTGRES_MAINTENANCE_DATABASE}" database.',
    ),
]

NamesArgument = Annotated[list[str], typer.Argument(metavar="DBNAME...", help="Names of the databases.")]


@contextlib.contextmanager
def _maintenance_connection(dsn: str) -> Generator[psycopg.Connection]:
    """Connects to the server's maintenance database with autocommit enabled.

    CREATE DATABASE and DROP DATABASE cannot run inside a transaction block.
    """
    try:
        conn = psycopg.connect(
            dsn,
            application_name=CLI_DB_APPLICATION_NAME,
            autocommit=True,
            dbname=POSTGRES_MAINTENANCE_DATABASE,
        )
    except (psycopg.OperationalError, psycopg.ProgrammingError) as exc:
        fail(f"could not connect: {exc}")
    try:
        yield conn
    finally:
        conn.close()


def _create_database(conn: psycopg.Connection, name: str) -> bool:
    """Creates a database, returning False if it already existed."""
    try:
        conn.execute(t"CREATE DATABASE {name:i}")
    except psycopg.errors.DuplicateDatabase:
        return False
    return True


def _create_redshift_database(url: sqlalchemy.URL, name: str) -> bool:
    """Creates a database on the Redshift cluster named in the URL, returning False if it already existed."""
    try:
        conn = psycopg2.connect(
            application_name=CLI_DB_APPLICATION_NAME,
            database=REDSHIFT_MAINTENANCE_DATABASE,
            host=url.host,
            password=url.password,
            port=url.port,
            user=url.username,
        )
    except psycopg2.OperationalError as exc:
        fail(f"could not connect: {exc}")
    conn.autocommit = True
    with contextlib.closing(conn), conn.cursor() as cur:
        try:
            cur.execute(psycopg2.sql.SQL("CREATE DATABASE {}").format(psycopg2.sql.Identifier(name)))
        except psycopg2.errors.DuplicateDatabase:
            return False
    return True


def create_database_if_absent(url: sqlalchemy.URL) -> None:
    """Creates the database named in a SQLAlchemy URL if it does not already exist.

    Only Postgres-family targets (which includes Redshift) are supported; other dialects are left untouched, as
    their "databases" are provisioned out of band.
    """
    if not dwh_utils.is_postgres(url):
        return
    if not url.database:
        fail("the DSN must name a database.", code=2)

    if dwh_utils.is_redshift(url):
        created = _create_redshift_database(url, url.database)
    else:
        # The URL is taken apart rather than rendered back to a string because SQLAlchemy does not escape the values
        # libpq requires escaped: a space in a password would produce an unparseable URI. Query parameters (sslmode
        # and friends) are passed through, except repeated ones, which SQLAlchemy represents as tuples and libpq
        # cannot express.
        dsn = psycopg.conninfo.make_conninfo(
            host=url.host,
            port=url.port,
            user=url.username,
            password=url.password,
            **{key: value for key, value in url.query.items() if isinstance(value, str)},
        )
        with _maintenance_connection(dsn) as conn:
            created = _create_database(conn, url.database)

    if created:
        console.print(f"Created database [cyan]{url.database}[/cyan].")


def create_database(
    names: NamesArgument,
    dsn: DsnOption,
    allow_existing: Annotated[
        bool,
        typer.Option(help="Leave databases that already exist alone instead of failing."),
    ] = False,
):
    """Creates one or more empty databases.

    Fails if a database already exists, unless --allow-existing is passed.
    """
    with _maintenance_connection(dsn) as conn:
        for name in names:
            if _create_database(conn, name):
                console.print(f"Created database [cyan]{name}[/cyan].")
            elif allow_existing:
                console.print(f"Database [cyan]{name}[/cyan] already exists.")
            else:
                fail(f"database {name} already exists.")


def _drop_database(conn: psycopg.Connection, name: str) -> None:
    """Drops a database, terminating its sessions. Template databases are unmarked first, as Postgres requires."""
    try:
        row = conn.execute(t"SELECT datistemplate FROM pg_database WHERE datname = {name}").fetchone()
        if row is not None and row[0]:
            conn.execute(t"ALTER DATABASE {name:i} IS_TEMPLATE false")
        conn.execute(t"DROP DATABASE {name:i} WITH (FORCE)")
    except psycopg.errors.InvalidCatalogName:
        console.print(f"Database [cyan]{name}[/cyan] does not exist.")
    except psycopg.errors.ObjectInUse as exc:
        fail(f"database {name} could not be dropped: {exc}")
    else:
        console.print(f"Dropped database [cyan]{name}[/cyan].")


def drop_database(
    dsn: DsnOption,
    names: Annotated[list[str] | None, typer.Argument(metavar="[DBNAME...]", help="Names of the databases.")] = None,
    prefix: Annotated[
        list[str] | None,
        typer.Option(help="Also drop every database whose name starts with this prefix. May be repeated."),
    ] = None,
):
    """Drops one or more databases, ignoring those that do not exist.

    Sessions connected to a database being dropped are terminated.
    """
    if not names and not prefix:
        fail("pass the names of the databases to drop, or --prefix.", code=2)
    with _maintenance_connection(dsn) as conn:
        for name in names or []:
            _drop_database(conn, name)
        for p in prefix or []:
            matches = conn.execute(
                t"SELECT datname FROM pg_database WHERE starts_with(datname, {p})"
                t" AND datname NOT IN ('postgres', 'template0', 'template1') ORDER BY datname"
            ).fetchall()
            for (name,) in matches:
                _drop_database(conn, name)


def drop_leftover_schemas(
    dsn: Annotated[
        str,
        typer.Option(help="The SQLAlchemy URL of the Postgres or Redshift database whose schemas to examine."),
    ],
):
    """Drops the schemas that test runs created in a shared warehouse more than a day after their run started.

    Tests that share a warehouse, such as CI's Redshift, create schemas whose names end with their run's suffix (see
    xngin.apiserver.testing.pg_helpers.with_name_suffix) and drop them when they finish. This drops the schemas of runs
    that never finished, such as cancelled CI runs. No test run lasts a day, so a schema that old is no longer in use.
    """
    # Imported here because the testing package is not needed by the other commands.
    from xngin.apiserver.testing.pg_helpers import is_leftover  # noqa: PLC0415

    url = sqlalchemy.make_url(dsn)
    if not dwh_utils.is_postgres(url):
        fail("the DSN must name a Postgres or Redshift database.", code=2)
    engine = cli_engine(url)
    now = datetime.now(UTC)
    try:
        with engine.connect() as conn:
            names = conn.execute(sqlalchemy.text("SELECT nspname FROM pg_namespace")).scalars().all()
        for name in sorted(name for name in names if is_leftover(name, now)):
            with engine.begin() as conn:
                conn.execute(sqlalchemy.text(f"DROP SCHEMA IF EXISTS {dwh_utils.pg_quote(name)} CASCADE"))
            console.print(f"Dropped schema [cyan]{name}[/cyan].")
    finally:
        engine.dispose()


def register(app: typer.Typer) -> None:
    app.command()(create_database)
    app.command()(drop_database)
    app.command(hidden=True)(drop_leftover_schemas)
