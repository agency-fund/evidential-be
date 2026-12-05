"""`create-testing-dwh` command: loads the testing CSV into a dev data warehouse."""

import base64
import contextlib
import csv
import io
import itertools
import json
import logging
import re
import shutil
import tempfile
import uuid
from compression import zstd
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import psycopg
import psycopg2
import sqlalchemy
import typer
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import make_url

from xngin.apiserver.certs import get_amazon_trust_ca_bundle_path
from xngin.apiserver.dwh import dwh_utils
from xngin.apiserver.dwh.dwh_utils import pg_quote
from xngin.cli.commands.databases import create_database_if_absent
from xngin.cli.common import cli_engine, fail

if TYPE_CHECKING:
    from pandas import DataFrame

_TESTING_DWH_RAW_DATA = Path(__file__).resolve().parent.parent.parent / "apiserver/testdata/testing_dwh.csv.zst"


class _TemplateTable(BaseModel):
    """One table of a --template file."""

    model_config = ConfigDict(extra="forbid")

    # Path to the CSV, relative to the template file.
    src: str
    # Path to the file to load instead of src into BigQuery, relative to the template file; e.g. newline-delimited JSON
    # for a table with RECORD or REPEATED columns, which BigQuery cannot load from CSV.
    bigquery_src: str | None = None
    # Path to the CSV to load instead of src into Redshift, relative to the template file; e.g. one whose SUPER values
    # are JSON where Postgres's CSV has array literals.
    redshift_src: str | None = None
    # The table's schema on Postgres and Redshift, overriding --schema-name. BigQuery uses the DSN's dataset.
    schema_name: str | None = None
    table_name: str
    views: list[str] = []


class _Template(BaseModel):
    """The tables to load, as read from a --template file such as apiserver/testdata/warehouses.json."""

    model_config = ConfigDict(extra="forbid")

    tables: list[_TemplateTable] = Field(min_length=1)


def _truncate_with_ellipsis(value: str) -> str:
    if len(value) > 250:
        return value[:247] + "..."
    return value


def _validate_src(v: Path) -> Path:
    allowed_extensions = (".csv", ".csv.zst", ".jsonl", ".jsonl.zst")
    for ext in allowed_extensions:
        if str(v).endswith(ext):
            return v
    raise typer.BadParameter("--src must end in .csv, .csv.zst, .jsonl or .jsonl.zst")


# We can detect files stored in git-lfs by looking for this prefix
_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/"


def _check_source_file(path: Path) -> None:
    """Fails with a helpful message if path is missing or is a Git LFS pointer rather than the data itself."""
    if not path.is_file():
        fail(f"{path} not found.", code=2)
    with path.open("rb") as f:
        head = f.read(len(_LFS_POINTER_PREFIX))
    if head == _LFS_POINTER_PREFIX:
        fail(
            f"{path} is a Git LFS pointer, not the data itself. Fetch the LFS files with "
            "`git lfs install --local && git lfs pull`, then try again.",
            code=2,
        )


def _df_to_ddl(df: DataFrame, *, table_name: str) -> str:
    """Helper to transform a DataFrame into a CREATE TABLE statement."""
    # TODO: replace these types with more generic/widely supported defaults.
    default_sql_type = "VARCHAR(255)"
    type_map = {
        "int64": "INTEGER",
        "float64": "DECIMAL",
        "object": "VARCHAR(255)",
        "datetime64[ns]": "TIMESTAMP",
        "bool": "BOOLEAN",
        "uuid": "UUID",  # Special case for UUIDs; not a real Pandas type.
    }
    # Check for UUID columns by trying to parse the first non-null value of string columns as UUID
    df_dtypes = {col: dtype for col, dtype in df.dtypes.items()}
    for col, dtype in df_dtypes.items():
        if dtype.name not in type_map:
            logging.warning(
                "Column '%s' has unknown SQL type for Pandas dtype '%s'. Using default: %s",
                col,
                dtype,
                default_sql_type,
            )
        if dtype == "object":
            nonnulls = df[col].dropna()
            first_val = nonnulls.iloc[0] if not nonnulls.empty else None
            try:
                uuid.UUID(first_val)
                df_dtypes[col] = "uuid"  # override with our special case
            except ValueError, AttributeError, TypeError:
                pass  # Not a UUID
    # Now generate the DDL.
    columns = [f"{pg_quote(str(col))} {type_map.get(str(dtype), default_sql_type)}" for col, dtype in df_dtypes.items()]
    return f"""CREATE TABLE {table_name} ({",\n    ".join(columns)});"""


@dataclass(frozen=True)
class _Source:
    """The CSV or newline-delimited JSON file being loaded."""

    path: Path
    is_compressed: bool
    is_jsonl: bool
    nrows: int | None


@dataclass(frozen=True)
class _Dest:
    """The destination database, schema, and table."""

    url: sqlalchemy.URL
    schema_name: str | None
    table_name: str
    full_table_name: str
    create_schema_ddl: str
    drop_table_ddl: str
    views: str | None


def _build_source(*, src: Path, nrows: int | None) -> _Source:
    return _Source(
        path=src,
        is_compressed=src.suffix == ".zst",
        is_jsonl=re.search(r"[.]jsonl([.]zst)?$", str(src)) is not None,
        nrows=nrows,
    )


def _build_dest(
    *,
    dsn: str,
    schema_name: str | None,
    table_name: str,
    password: str | None,
    views: str | None,
) -> _Dest:
    url = make_url(dsn)
    print(
        f"create_testing_dwh: {url.set(password=None)} backend={url.get_backend_name()} "
        f"driver={url.get_driver_name()} dialect={url.get_dialect().__name__}"
    )

    if password is not None and url.username is not None:
        url = url.set(password=password)

    full_table_name = pg_quote(schema_name, table_name) if schema_name else pg_quote(table_name)
    return _Dest(
        url=url,
        schema_name=schema_name,
        table_name=table_name,
        full_table_name=full_table_name,
        create_schema_ddl=f"CREATE SCHEMA IF NOT EXISTS {pg_quote(schema_name)}" if schema_name else "",
        # CASCADE drops the table's views, which are created again after loading.
        drop_table_ddl=f"DROP TABLE IF EXISTS {full_table_name} CASCADE",
        views=views,
    )


def _read_csv(source: _Source) -> DataFrame:
    from pandas import read_csv as pd_read_csv  # noqa: PLC0415

    return pd_read_csv(source.path, nrows=source.nrows)


def _provided_ddl(source: _Source, flavor: str, table_name: str) -> str | None:
    """Returns the hard-coded DDL for this flavor of warehouse if a .{flavor}.ddl file sits next to the source.

    A flavor-specific source, such as x.redshift.csv.zst, shares x.redshift.ddl with x.csv.zst.
    """
    ddl_file = Path(re.sub(rf"([.]{flavor})?[.](csv|jsonl)([.]zst)?$", f".{flavor}.ddl", str(source.path)))
    if not ddl_file.exists():
        return None
    print(f"Using provided DDL from {ddl_file}")
    return ddl_file.read_text().replace("{{table_name}}", table_name)


def _get_ddl_magic(source: _Source, dest: _Dest, flavor: str) -> str:
    """Gets the hard-coded DDL if available, or infers it using Pandas."""
    ddl = _provided_ddl(source, flavor, dest.full_table_name)
    if ddl is None:
        print("Using inferred DDL (warning: may lose fidelity!)")
        ddl = _df_to_ddl(_read_csv(source), table_name=dest.full_table_name)
    return ddl


def _drop_and_create(cur, dest: _Dest, create_table_ddl: str) -> None:
    if dest.schema_name is not None:
        cur.execute(dest.create_schema_ddl)
    cur.execute(dest.drop_table_ddl)
    cur.execute(create_table_ddl)


def _count(cur, dest: _Dest) -> int:
    if dwh_utils.is_bigquery(dest.url):
        cur.execute(f"SELECT COUNT(*) FROM `{dest.url.database}.{dest.table_name}`")  # noqa: S608
    else:
        cur.execute(f"SELECT COUNT(*) FROM {dest.full_table_name}")  # noqa: S608
    return int(cur.fetchone()[0])


def _maybe_create_views(cur, dest: _Dest) -> None:
    if not dest.views:
        return
    view_names = [s.strip() for s in dest.views.split(",")]
    print(f"Creating views: {', '.join(sorted(view_names))}...")
    for view_name in view_names:
        qualified_view_name = pg_quote(dest.schema_name, view_name) if dest.schema_name else pg_quote(view_name)
        cur.execute(
            f"CREATE OR REPLACE VIEW {qualified_view_name} AS SELECT * FROM {dest.full_table_name}"  # noqa: S608
        )


def _count_if_table_exists(cur, dest: _Dest) -> int | None:
    """Returns the table's row count, or None if the table does not exist."""
    if dwh_utils.is_bigquery(dest.url):
        from google.api_core.exceptions import NotFound  # noqa: PLC0415
        from google.cloud.bigquery.dbapi import exceptions as bq_exceptions  # noqa: PLC0415

        try:
            return _count(cur, dest)
        except bq_exceptions.DatabaseError as exc:
            # BigQuery collapses every server-side failure into DatabaseError; only the API error it wraps
            # distinguishes a missing table from one we should not swallow.
            if exc.args and isinstance(exc.args[0], NotFound):
                return None
            raise

    try:
        return _count(cur, dest)
    except (
        psycopg.errors.UndefinedTable,
        psycopg2.errors.UndefinedTable,
        sqlalchemy.exc.OperationalError,
    ):
        return None


def _table_is_populated(dest: _Dest) -> bool:
    """Returns True iff the table already exists and contains one or more rows."""
    engine = cli_engine(dest.url)
    conn = engine.raw_connection()
    try:
        # BigQuery's cursor implements close() but not the context manager protocol, so closing() is used rather
        # than `with conn.cursor()`.
        with contextlib.closing(conn.cursor()) as cur:
            ct = _count_if_table_exists(cur, dest)
    finally:
        conn.close()
        engine.dispose()

    if ct is None:
        print(f"Table {dest.table_name} does not exist; creating...\n")
        return False
    if ct > 0:
        print(f"Table {dest.table_name} already exists (nrows={ct}).\n")
        return True
    print(f"Table {dest.table_name} already exists but is empty.\n")
    return False


def _load_redshift(source: _Source, dest: _Dest, *, bucket: str | None, iam_role: str | None) -> None:
    import boto3  # noqa: PLC0415

    if not bucket:
        fail("--bucket is required when importing into Redshift.", code=2)
    if not iam_role:
        fail("--iam-role is required when importing into Redshift.", code=2)
    with (
        psycopg2.connect(
            database=dest.url.database,
            host=dest.url.host,
            password=dest.url.password,
            port=dest.url.port,
            user=dest.url.username,
            sslmode="verify-full",
            sslrootcert=get_amazon_trust_ca_bundle_path(),
        ) as conn,
        conn.cursor() as cur,
    ):
        ddl = _get_ddl_magic(source, dest, "redshift")
        _drop_and_create(cur, dest, ddl)
        key = source.path.name
        print(f"Uploading to s3://{bucket}/{key}...")
        s3 = boto3.client("s3")
        s3.upload_file(source.path, bucket, f"{key}")
        try:
            print("Loading...")
            compression_hint = "ZSTD" if source.is_compressed else ""
            cur.execute(
                f"COPY {dest.full_table_name} FROM 's3://{bucket}/{key}' "
                f"IAM_ROLE '{iam_role}' FORMAT CSV IGNOREHEADER 1 TIMEFORMAT 'auto' {compression_hint};"
            )
            print(f"Loaded {_count(cur, dest)} rows into {dest.full_table_name}.")
        finally:
            print("Deleting temporary file...")
            s3.delete_object(Bucket=bucket, Key=key)
        _maybe_create_views(cur, dest)


def _bigquery_client(url: sqlalchemy.URL):
    """A BigQuery client using the credentials named in the sqlalchemy-bigquery URL, else Application Default."""
    from google.cloud import bigquery  # noqa: PLC0415
    from google.oauth2 import service_account  # noqa: PLC0415

    credentials = None
    if isinstance(encoded := url.query.get("credentials_base64"), str):
        credentials = service_account.Credentials.from_service_account_info(json.loads(base64.b64decode(encoded)))
    elif isinstance(path := url.query.get("credentials_path"), str):
        credentials = service_account.Credentials.from_service_account_file(path)
    return bigquery.Client(project=url.host, credentials=credentials)


def _open_binary(source: _Source) -> io.BufferedIOBase:
    """Opens the source for reading bytes, decompressing on the fly when needed."""
    return zstd.open(source.path, "rb") if source.is_compressed else source.path.open("rb")


def _load_bigquery(source: _Source, dest: _Dest) -> None:
    table = f"{dest.url.database}.{dest.table_name}"
    ddl = _provided_ddl(source, "bigquery", f"`{table}`")
    if ddl is None:
        if source.is_jsonl:
            fail(f"Loading {source.path} into BigQuery requires a .bigquery.ddl file next to it.", code=2)
        import pandas_gbq  # noqa: PLC0415

        print("Loading using an inferred schema (warning: may lose fidelity!)...")
        pandas_gbq.to_gbq(_read_csv(source), table, project_id=dest.url.host, if_exists="replace")
        return

    from google.cloud import bigquery  # noqa: PLC0415

    client = _bigquery_client(dest.url)
    client.query(f"DROP TABLE IF EXISTS `{table}`").result()
    client.query(ddl).result()
    # The table created from the DDL supplies the schema; the load job only parses the values against it. BigQuery's
    # readers do not understand zstd, so the source is decompressed into a temporary file first.
    if source.is_jsonl:
        # Unlike CSV, newline-delimited JSON can populate RECORD and REPEATED columns.
        job_config = bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.NEWLINE_DELIMITED_JSON,
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        )
        header_lines = 0
    else:
        job_config = bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.CSV,
            skip_leading_rows=1,
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        )
        header_lines = 1
    with tempfile.TemporaryFile() as staged, _open_binary(source) as reader:
        if source.nrows is None:
            shutil.copyfileobj(reader, staged, 1 << 20)
        else:
            staged.writelines(itertools.islice(reader, source.nrows + header_lines))
        print(f"Uploading {staged.tell() / (1 << 20):.1f} MiB of {job_config.source_format} to BigQuery...")
        job = client.load_table_from_file(staged, f"{client.project}.{table}", job_config=job_config, rewind=True)
        job.result()
    print(f"Loaded {job.output_rows} rows into {table}.")


def _load_postgres(source: _Source, dest: _Dest) -> None:
    engine = cli_engine(dest.url)
    ddl = _get_ddl_magic(source, dest, "postgres")
    try:
        with engine.begin() as conn:
            cursor = conn.connection.cursor()
            _drop_and_create(cursor, dest, ddl)
            opener = (lambda x: zstd.open(x, "rt", encoding="utf-8")) if source.is_compressed else open
            with opener(source.path) as reader:
                cols = next(csv.reader([reader.readline()]))
                sql = (
                    f"COPY {dest.full_table_name} ({', '.join(pg_quote(c) for c in cols)}) "
                    "FROM STDIN (FORMAT CSV, DELIMITER ',')"
                )
                print(f"SQL: {_truncate_with_ellipsis(sql)}")
                if dest.url.get_driver_name() == "psycopg":
                    print("Loading via psycopg3 COPY FROM STDIN...")
                    with cursor.copy(sql) as copy:
                        while data := reader.read(1 << 20):
                            copy.write(data)
                else:
                    print("Loading via psycopg2 copy_expert...")
                    cursor.copy_expert(sql, reader)

            print(f"Loaded {cursor.rowcount} rows into {dest.full_table_name}.")
            _maybe_create_views(cursor, dest)
    finally:
        # Closes the pooled connection now, rather than whenever the engine is garbage collected.
        engine.dispose()


def _template_src(table: _TemplateTable, url: sqlalchemy.URL) -> str:
    """The source a template table loads from into the warehouse at url."""
    if dwh_utils.is_bigquery(url) and table.bigquery_src:
        return table.bigquery_src
    if dwh_utils.is_redshift(url) and table.redshift_src:
        return table.redshift_src
    return table.src


def create_testing_dwh(
    dsn: Annotated[str, typer.Option(help="The SQLAlchemy URL for the database.")],
    src: Annotated[
        Path,
        typer.Option(
            help="Local path to the testing data warehouse CSV, or newline-delimited JSON for BigQuery. This may be "
            "zstd-compressed and must end in .csv, .csv.zst, .jsonl, or .jsonl.zst.",
            callback=_validate_src,
        ),
    ] = _TESTING_DWH_RAW_DATA,
    nrows: Annotated[
        int | None,
        typer.Option(
            help="Limits the number of rows to load from the CSV. Does not apply to the data load "
            "of Redshift or Postgres connections, but will be applied to schema inference and to BigQuery loads."
        ),
    ] = None,
    schema_name: Annotated[
        str | None,
        typer.Option(
            help="Desired schema to use with the table, else uses your warehouse's default schema. Only applies to "
            "Postgres-like databases."
        ),
    ] = None,
    table_name: Annotated[
        str | None,
        typer.Option(
            help="Desired name of the data warehouse table (default: dwh). This will be replaced if it already exists.",
        ),
    ] = None,
    bucket: Annotated[
        str | None,
        typer.Option(
            help="Name of the temporary S3 bucket that is readable by Redshift when --iam-role is "
            "assumed, and writable with your own AWS credentials to upload & delete the temp data. "
            "Required when connecting to Redshift."
        ),
    ] = None,
    iam_role: Annotated[
        str | None,
        typer.Option(
            help="ARN of an IAM Role for Redshift to assume when reading from the bucket specified by --bucket. "
            "Required when connecting to Redshift."
        ),
    ] = None,
    password: Annotated[str | None, typer.Option(envvar="PGPASSWORD", help="The database password.")] = None,
    create_db: Annotated[
        bool,
        typer.Option(help="Create the database if it does not yet exist (Postgres and Redshift only)."),
    ] = False,
    allow_existing: Annotated[
        bool,
        typer.Option(help="True if you only want to create the table if it does not exist."),
    ] = False,
    views: Annotated[
        str | None,
        typer.Option(
            help="Comma-separated view names to create as aliases for the dwh table. "
            "Only supported on Postgres and Redshift."
        ),
    ] = None,
    template: Annotated[
        Path | None,
        typer.Option(
            help="JSON file listing several tables to load, each with its CSV (relative to the file), table name, "
            "and views, and optionally a schema and separate sources for BigQuery and Redshift; e.g. "
            "src/xngin/apiserver/testdata/warehouses.json. Replaces --src, --table-name, and --views.",
            exists=True,
            dir_okay=False,
        ),
    ] = None,
):
    """Loads the testing data warehouse CSV into a database.

    Any existing table will be replaced unless --allow-existing is used. With --template, each of the tables listed in
    the template file is loaded in turn. Each entry of the template's "tables" list has:

      src           the CSV, relative to the template file
      table_name    the table to create
      views         (optional) names of views to create as aliases of the table
      schema_name   (optional) the table's schema on Postgres and Redshift, overriding --schema-name
      bigquery_src  (optional) the file to load instead of src into BigQuery, e.g. newline-delimited JSON
      redshift_src  (optional) the CSV to load instead of src into Redshift

    For Postgres and Redshift (psycopg or psycopg2) connections, the table DDL will be read from a
    .{postgres|redshift}.ddl file in the same directory as the source CSV, or inferred via Pandas if
    that file does not exist.  The CSV file is parsed using their native server-side CSV parsers.

    On BigQuery, the table DDL will be read from a .bigquery.ddl file in the same directory as the source CSV and the
    CSV is parsed by a BigQuery load job against that schema. If that file does not exist, the CSV is parsed by Pandas
    and the schema inferred by pandas-gbq (dates, timestamps and UUIDs become STRING; DECIMAL becomes FLOAT64).

    A newline-delimited JSON source (.jsonl or .jsonl.zst) can be loaded only into BigQuery, and requires the
    .bigquery.ddl file. Unlike CSV, it can populate RECORD and REPEATED columns.

    Postgres connections may be specified with postgresql://, postgresql+psycopg://, or postgresql+psycopg2:// prefixes.

    Redshift connections must be specified with postgresql+psycopg2:// prefix.

    Due to variations in all of the above, the loaded data may vary in small ways when loaded with different data
    stores. E.g. floats may not roundtrip.

    Schema, table, view and column names are quoted, so they may contain spaces and punctuation. Redshift (with
    enable_case_sensitive_identifier off, the default) stores them in lowercase nonetheless.
    """
    if template is None:
        tables = [(src, schema_name, table_name or "dwh", views)]
    else:
        if table_name is not None:
            fail("--template cannot be combined with --table-name.", code=2)
        try:
            parsed = _Template.model_validate_json(template.read_text())
        except (OSError, ValidationError) as exc:
            fail(f"could not read --template {template}: {exc}", code=2)
        url = make_url(dsn)
        tables = [
            (
                _validate_src(template.parent / _template_src(t, url)),
                t.schema_name or schema_name,
                t.table_name,
                ",".join(t.views) or None,
            )
            for t in parsed.tables
        ]

    dests = [
        (
            _build_source(src=table_src, nrows=nrows),
            _build_dest(
                dsn=dsn,
                schema_name=table_schema_name,
                table_name=table_table_name,
                password=password,
                views=table_views,
            ),
        )
        for table_src, table_schema_name, table_table_name, table_views in tables
    ]

    for source, _ in dests:
        _check_source_file(source.path)

    if create_db:
        create_database_if_absent(dests[0][1].url)

    for source, dest in dests:
        if source.is_jsonl and not dwh_utils.is_bigquery(dest.url):
            fail(f"{source.path} is newline-delimited JSON, which can only be loaded into BigQuery.", code=2)
        if allow_existing and _table_is_populated(dest):
            continue
        if dwh_utils.is_redshift(dest.url):
            _load_redshift(source, dest, bucket=bucket, iam_role=iam_role)
        elif dwh_utils.is_bigquery(dest.url):
            _load_bigquery(source, dest)
        elif dwh_utils.is_postgres(dest.url):
            _load_postgres(source, dest)
        else:
            fail("Unrecognized database driver.", code=2)


def register(app: typer.Typer) -> None:
    app.command()(create_testing_dwh)
