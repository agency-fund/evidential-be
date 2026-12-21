"""Tests of when a datasource update may reuse the stored credentials."""

import base64
import json
from typing import Any

import pytest
from sqlalchemy.orm import Session

from xngin.apiserver import settings
from xngin.apiserver.routers.admin.admin_api_converters import (
    CREDENTIALS_DESTINATION_CHANGED_MESSAGE,
    CredentialsUnavailableError,
    api_dsn_to_settings_dwh,
    settings_dwh_to_api_dsn,
)
from xngin.apiserver.routers.admin.admin_api_types import (
    AddMemberToOrganizationRequest,
    BqDsn,
    CreateDatasourceRequest,
    CreateOrganizationRequest,
    Hidden,
    PostgresDsn,
    RedshiftDsn,
    RevealedStr,
    UpdateDatasourceRequest,
)
from xngin.apiserver.routers.auth.auth_dependencies import UNPRIVILEGED_EMAIL
from xngin.apiserver.sqla import tables
from xngin.apiserver.testing.admin_api_client import AdminAPIClient
from xngin.apiserver.testing.assertions import expect_status_code

STORED_PASSWORD = "stored-password"

SERVICE_ACCOUNT_JSON = json.dumps({
    "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
    "client_email": "",
    "client_x509_cert_url": "https://www.googleapis.com/robot/v1/metadata/x509/sa",
    "private_key": "",
    "private_key_id": "",
    "project_id": "",
    "token_uri": "https://oauth2.googleapis.com/token",
    "type": "service_account",
})


def _stored_postgres(**overrides: Any) -> settings.Dsn:
    fields: dict[str, Any] = {
        "driver": "postgresql+psycopg",
        "host": "db.example.com",
        "port": 5432,
        "user": "analytics",
        "password": STORED_PASSWORD,
        "dbname": "dwh",
        "sslmode": "require",
        "search_path": None,
    }
    return settings.Dsn(**{**fields, **overrides})


def _postgres_update(**overrides: Any) -> PostgresDsn:
    fields: dict[str, Any] = {
        "host": "db.example.com",
        "port": 5432,
        "user": "analytics",
        "password": Hidden(),
        "dbname": "dwh",
        "sslmode": "require",
        "search_path": None,
    }
    return PostgresDsn(**{**fields, **overrides})


def _stored_redshift() -> settings.Dsn:
    return _stored_postgres(
        driver="postgresql+psycopg2",
        host="wg.123456789012.us-east-1.redshift-serverless.amazonaws.com",
        port=5439,
        sslmode="verify-full",
    )


def _redshift_update(**overrides: Any) -> RedshiftDsn:
    fields: dict[str, Any] = {
        "host": "wg.123456789012.us-east-1.redshift-serverless.amazonaws.com",
        "port": 5439,
        "user": "analytics",
        "password": Hidden(),
        "dbname": "dwh",
        "search_path": None,
    }
    return RedshiftDsn(**{**fields, **overrides})


def _stored_bigquery() -> settings.BqDsn:
    return settings.BqDsn(
        driver="bigquery",
        project_id="project-one",
        dataset_id="dataset_one",
        credentials=settings.GcpServiceAccountInfo(
            content_base64=base64.standard_b64encode(SERVICE_ACCOUNT_JSON.encode()).decode()
        ),
    )


@pytest.mark.parametrize(
    "update",
    [
        pytest.param(_postgres_update(), id="unchanged"),
        pytest.param(_postgres_update(search_path="analytics,public"), id="search_path"),
    ],
)
def test_hidden_password_is_reused_for_the_same_postgres_connection(update: PostgresDsn):
    converted = api_dsn_to_settings_dwh(update, _stored_postgres())

    assert isinstance(converted, settings.Dsn)
    assert converted.password == STORED_PASSWORD
    assert converted.search_path == update.search_path
    assert converted.sslmode == update.sslmode


@pytest.mark.parametrize(
    "update",
    [
        pytest.param(_postgres_update(host="attacker.example.com"), id="host"),
        pytest.param(_postgres_update(host="DB.example.com"), id="host-case"),
        pytest.param(_postgres_update(port=5433), id="port"),
        pytest.param(_postgres_update(user="postgres"), id="user"),
        pytest.param(_postgres_update(dbname="other"), id="dbname"),
    ],
)
def test_hidden_password_is_refused_for_a_different_postgres_connection(update: PostgresDsn):
    with pytest.raises(CredentialsUnavailableError, match="must be entered again") as exc:
        api_dsn_to_settings_dwh(update, _stored_postgres())
    assert str(exc.value) == CREDENTIALS_DESTINATION_CHANGED_MESSAGE

    with_password = update.model_copy(update={"password": RevealedStr(value="entered-again")})
    converted = api_dsn_to_settings_dwh(with_password, _stored_postgres())
    assert isinstance(converted, settings.Dsn)
    assert converted.password == "entered-again"


@pytest.mark.parametrize(
    ("stored_sslmode", "update_sslmode", "allowed"),
    [
        ("verify-full", "verify-ca", False),
        ("verify-full", "require", False),
        ("verify-ca", "require", False),
        ("verify-ca", "disable", False),
        ("require", "disable", False),
        ("disable", "require", True),
        ("disable", "disable", True),
        ("verify-ca", "verify-full", True),
        ("verify-full", "verify-full", True),
    ],
)
def test_hidden_password_is_reused_only_if_sslmode_is_not_weakened(
    stored_sslmode: str, update_sslmode: str, allowed: bool
):
    stored = _stored_postgres(sslmode=stored_sslmode)
    update = _postgres_update(sslmode=update_sslmode)

    if allowed:
        converted = api_dsn_to_settings_dwh(update, stored)
        assert isinstance(converted, settings.Dsn)
        assert converted.password == STORED_PASSWORD
    else:
        with pytest.raises(CredentialsUnavailableError, match="must be entered again"):
            api_dsn_to_settings_dwh(update, stored)


def test_hidden_password_is_reused_when_only_the_driver_differs():
    """A Redshift datasource whose hostname is not recognizably Redshift's is read back as Postgres."""
    created = api_dsn_to_settings_dwh(
        _redshift_update(host="warehouse.corp.example.com", password=RevealedStr(value=STORED_PASSWORD))
    )
    assert isinstance(created, settings.Dsn)
    assert created.driver == "postgresql+psycopg2"
    read_back = settings_dwh_to_api_dsn(created)
    assert isinstance(read_back, PostgresDsn)
    assert isinstance(read_back.password, Hidden)

    converted = api_dsn_to_settings_dwh(read_back, created)

    assert isinstance(converted, settings.Dsn)
    assert converted.password == STORED_PASSWORD
    assert converted.sslmode == "verify-full"

    with pytest.raises(CredentialsUnavailableError, match="must be entered again"):
        api_dsn_to_settings_dwh(read_back.model_copy(update={"sslmode": "require"}), created)
    with pytest.raises(CredentialsUnavailableError, match="must be entered again"):
        api_dsn_to_settings_dwh(read_back.model_copy(update={"host": "attacker.example.com"}), created)


def test_hidden_password_is_reused_for_the_same_redshift_connection():
    converted = api_dsn_to_settings_dwh(_redshift_update(search_path="analytics"), _stored_redshift())

    assert isinstance(converted, settings.Dsn)
    assert converted.password == STORED_PASSWORD
    assert converted.driver == "postgresql+psycopg2"
    assert converted.sslmode == "verify-full"


@pytest.mark.parametrize(
    "update",
    [
        pytest.param(_redshift_update(host="attacker.redshift.amazonaws.com"), id="host"),
        pytest.param(_redshift_update(port=5440), id="port"),
        pytest.param(_redshift_update(user="admin"), id="user"),
        pytest.param(_redshift_update(dbname="other"), id="dbname"),
    ],
)
def test_hidden_password_is_refused_for_a_different_redshift_connection(update: RedshiftDsn):
    with pytest.raises(CredentialsUnavailableError, match="must be entered again"):
        api_dsn_to_settings_dwh(update, _stored_redshift())


def test_hidden_bigquery_credentials_are_reused_within_the_same_project():
    stored = _stored_bigquery()
    update = BqDsn(project_id="project-one", dataset_id="dataset_two", credentials=Hidden())

    converted = api_dsn_to_settings_dwh(update, stored)

    assert isinstance(converted, settings.BqDsn)
    assert converted.dataset_id == "dataset_two"
    assert converted.credentials == stored.credentials


def test_hidden_bigquery_credentials_are_reused_for_a_different_project():
    stored = _stored_bigquery()
    update = BqDsn(project_id="project-two", dataset_id="dataset_one", credentials=Hidden())

    converted = api_dsn_to_settings_dwh(update, stored)

    assert isinstance(converted, settings.BqDsn)
    assert converted.project_id == "project-two"
    assert converted.credentials == stored.credentials


def test_member_cannot_redirect_stored_password_to_another_host(
    xngin_session: Session, aclient: AdminAPIClient, aclient_unpriv: AdminAPIClient
):
    org_id = aclient.create_organizations(body=CreateOrganizationRequest(name="redirect stored password")).data.id
    original = PostgresDsn(
        host="127.0.0.1",
        port=5499,
        user="analytics",
        password=RevealedStr(value=STORED_PASSWORD),
        dbname="dwh",
        sslmode="require",
        search_path=None,
    )
    datasource_id = aclient.create_datasource(
        body=CreateDatasourceRequest(organization_id=org_id, name="prod dwh", dsn=original)
    ).data.id
    aclient.add_member_to_organization(
        organization_id=org_id, body=AddMemberToOrganizationRequest(email=UNPRIVILEGED_EMAIL)
    )

    redirected = original.model_copy(update={"host": "127.0.0.2", "password": Hidden(), "sslmode": "disable"})
    with expect_status_code(422, detail_eq=CREDENTIALS_DESTINATION_CHANGED_MESSAGE):
        aclient_unpriv.update_datasource(datasource_id=datasource_id, body=UpdateDatasourceRequest(dsn=redirected))

    stored = xngin_session.get_one(tables.Datasource, datasource_id).get_config().dwh
    assert isinstance(stored, settings.Dsn)
    assert stored.host == "127.0.0.1"
    assert stored.sslmode == "require"
    assert stored.password == STORED_PASSWORD

    aclient_unpriv.update_datasource(
        datasource_id=datasource_id,
        body=UpdateDatasourceRequest(
            name="renamed", dsn=original.model_copy(update={"password": Hidden(), "search_path": "analytics"})
        ),
    )
    xngin_session.expire_all()
    stored = xngin_session.get_one(tables.Datasource, datasource_id).get_config().dwh
    assert isinstance(stored, settings.Dsn)
    assert stored.search_path == "analytics"
    assert stored.password == STORED_PASSWORD

    aclient_unpriv.update_datasource(
        datasource_id=datasource_id,
        body=UpdateDatasourceRequest(
            dsn=redirected.model_copy(update={"password": RevealedStr(value="members-own-password")})
        ),
    )
    xngin_session.expire_all()
    stored = xngin_session.get_one(tables.Datasource, datasource_id).get_config().dwh
    assert isinstance(stored, settings.Dsn)
    assert stored.host == "127.0.0.2"
    assert stored.password == "members-own-password"
