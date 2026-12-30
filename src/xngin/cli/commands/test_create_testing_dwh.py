"""Tests of create-testing-dwh that need no warehouse.

See test_create_testing_dwh_postgres.py and test_create_testing_dwh_bigquery.py for the tests that load one.
"""

import csv
import json
import re
from compression import zstd
from pathlib import Path

import pytest
import typer
from sqlalchemy import make_url

from xngin.apiserver import flags
from xngin.apiserver.testing import stress_dwh_def
from xngin.cli.commands.create_testing_dwh import (
    _build_source,  # noqa: PLC2701
    _provided_ddl,  # noqa: PLC2701
    _template_src,  # noqa: PLC2701
    _TemplateTable,  # noqa: PLC2701
    create_testing_dwh,
)

TESTDATA = Path(__file__).resolve().parent.parent.parent / "apiserver/testdata"


def test_a_git_lfs_pointer_is_refused_with_a_hint(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    src = tmp_path / "rows.csv.zst"
    src.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n")
    with pytest.raises(typer.Exit) as exc:
        create_testing_dwh(dsn=flags.XNGIN_DEVDWH_DSN, src=src, table_name="never_created")
    assert exc.value.exit_code == 2
    assert "git lfs pull" in " ".join(capsys.readouterr().err.split())


def test_a_missing_source_is_refused(tmp_path: Path):
    with pytest.raises(typer.Exit) as exc:
        create_testing_dwh(dsn=flags.XNGIN_DEVDWH_DSN, src=tmp_path / "absent.csv", table_name="never_created")
    assert exc.value.exit_code == 2


def test_jsonl_is_refused_for_postgres(tmp_path: Path):
    src = tmp_path / "rows.jsonl"
    src.write_text('{"id": 1}\n')
    with pytest.raises(typer.Exit) as exc:
        create_testing_dwh(dsn=flags.XNGIN_DEVDWH_DSN, src=src, table_name="never_created")
    assert exc.value.exit_code == 2


@pytest.mark.parametrize(("name", "content"), [("rows.jsonl.zst", b'{"id": 1}\n'), ("rows.csv.zst", b"id\n1\n")])
def test_bigquery_requires_ddl(tmp_path: Path, name: str, content: bytes):
    src = tmp_path / name
    src.write_bytes(zstd.compress(content))
    with pytest.raises(typer.Exit) as exc:
        create_testing_dwh(dsn="bigquery://some-project/some_dataset", src=src, table_name="never_created")
    assert exc.value.exit_code == 2


@pytest.mark.parametrize("flavor", ["postgres", "redshift", "bigquery"])
def test_the_wide_ddl_matches_the_csv_header(flavor: str):
    """BigQuery and Redshift load CSV columns by position, so the DDL must list them in the same order."""
    with zstd.open(TESTDATA / "wide_dwh.csv.zst", "rt", encoding="utf-8") as f:
        header = next(csv.reader(f))
    ddl = (TESTDATA / f"wide_dwh.{flavor}.ddl").read_text()
    assert re.findall(r"^  (\w+) ", ddl, re.MULTILINE) == header


def test_the_stress_files_match_their_definitions():
    """The files tools/generate_stress_dwh.py writes must be regenerated when stress_dwh_def changes."""
    rows = stress_dwh_def.generate_rows()
    with zstd.open(TESTDATA / "stress_dwh.csv.zst", "rt", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.reader(f))
    assert csv_rows[0] == [c.name for c in stress_dwh_def.POSTGRES.columns]
    assert [int(r[0]) for r in csv_rows[1:]] == [row["id"] for row in rows]

    # Redshift's CSV holds the same rows, with arrays as JSON for its SUPER column.
    with zstd.open(TESTDATA / "stress_dwh.redshift.csv.zst", "rt", encoding="utf-8", newline="") as f:
        redshift_rows = list(csv.reader(f))
    assert redshift_rows[0] == [c.name for c in stress_dwh_def.REDSHIFT.columns]
    tags = redshift_rows[0].index(stress_dwh_def.REDSHIFT.column("tags").name)
    assert [json.loads(r[tags]) for r in redshift_rows[1:]] == [row["tags"] for row in rows]

    with zstd.open(TESTDATA / "stress_dwh.jsonl.zst", "rt", encoding="utf-8") as f:
        json_rows = [json.loads(line) for line in f]
    assert json_rows == [json.loads(json.dumps(stress_dwh_def.bigquery_row(row))) for row in rows]

    for flavor, table in (
        ("postgres", stress_dwh_def.POSTGRES),
        ("redshift", stress_dwh_def.REDSHIFT),
        ("bigquery", stress_dwh_def.BIGQUERY),
    ):
        ddl = (TESTDATA / f"stress_dwh.{flavor}.ddl").read_text()
        for column in table.columns:
            assert column.ddl_type in ddl


def test_a_template_table_loads_its_own_source_into_each_warehouse():
    table = _TemplateTable(src="x.csv", bigquery_src="x.jsonl", redshift_src="x.redshift.csv", table_name="x")
    redshift = make_url("postgresql+psycopg2://u:p@wg.123.us-west-2.redshift-serverless.amazonaws.com:5439/dev")
    assert _template_src(table, redshift) == "x.redshift.csv"
    assert _template_src(table, make_url("bigquery://project/dataset")) == "x.jsonl"
    assert _template_src(table, make_url(flags.XNGIN_DEVDWH_DSN)) == "x.csv"
    assert _template_src(_TemplateTable(src="x.csv", table_name="x"), redshift) == "x.csv"


def test_a_flavored_source_shares_the_flavor_ddl(tmp_path: Path):
    (tmp_path / "x.redshift.ddl").write_text("CREATE TABLE {{table_name}} (id INTEGER);")
    for name in ("x.csv.zst", "x.redshift.csv.zst"):
        source = _build_source(src=tmp_path / name, nrows=None)
        assert _provided_ddl(source, "redshift", '"t"') == 'CREATE TABLE "t" (id INTEGER);'
        assert _provided_ddl(source, "postgres", '"t"') is None
