"""Tests of the endpoints that BigQuery service account credentials may name."""

import base64
import json
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy.orm import Session

from xngin.apiserver import settings
from xngin.apiserver.routers.admin import admin_api_types as aapi
from xngin.apiserver.routers.admin.admin_api_types import (
    BqDsn,
    CreateDatasourceRequest,
    CreateOrganizationRequest,
    GcpServiceAccount,
    UpdateDatasourceRequest,
)
from xngin.apiserver.routers.common_api_types import (
    GCP_SERVICE_ACCOUNT_TOKEN_URI,
    GCP_SERVICE_ACCOUNT_TOKEN_URIS,
    validate_gcp_service_account_endpoints,
    validate_gcp_service_account_info_json,
)
from xngin.apiserver.sqla import tables
from xngin.apiserver.testing.admin_api_client import AdminAPIClient
from xngin.apiserver.testing.assertions import expect_status_code

SERVICE_ACCOUNT: dict[str, Any] = {
    "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
    "client_email": "",
    "client_id": "",
    "client_x509_cert_url": "https://www.googleapis.com/robot/v1/metadata/x509/sa",
    "private_key": "",
    "private_key_id": "",
    "project_id": "",
    "token_uri": GCP_SERVICE_ACCOUNT_TOKEN_URI,
    "type": "service_account",
    "universe_domain": "googleapis.com",
}


def _service_account_json(**overrides: Any) -> str:
    """Returns SERVICE_ACCOUNT as JSON, with fields replaced by overrides. An override of ... removes the field."""
    merged = {**SERVICE_ACCOUNT, **overrides}
    return json.dumps({k: v for k, v in merged.items() if v is not ...})


@pytest.mark.parametrize(
    ("content", "message"),
    [
        pytest.param(
            _service_account_json(token_uri="http://10.0.0.5/internal/admin"),
            'must have token_uri="https://oauth2.googleapis.com/token"',
            id="token_uri-internal",
        ),
        pytest.param(
            _service_account_json(token_uri="https://oauth2.googleapis.com/token?x=1"),
            "must have token_uri=",
            id="token_uri-suffix",
        ),
        pytest.param(
            _service_account_json(token_uri="https://oauth2.googleapis.com.attacker.example/token"),
            "must have token_uri=",
            id="token_uri-lookalike",
        ),
        pytest.param(_service_account_json(token_uri=""), "must have token_uri=", id="token_uri-empty"),
        pytest.param(_service_account_json(token_uri=...), "must have token_uri=", id="token_uri-missing"),
        pytest.param(_service_account_json(token_uri=None), "must have token_uri=", id="token_uri-null"),
        pytest.param(
            _service_account_json(token_uri=[GCP_SERVICE_ACCOUNT_TOKEN_URI]),
            "must have token_uri=",
            id="token_uri-list",
        ),
        pytest.param(
            _service_account_json(auth_uri="https://accounts.google.com.attacker.example/o/oauth2/auth"),
            'must have auth_uri starting with "https://accounts.google.com/"',
            id="auth_uri-lookalike",
        ),
        pytest.param(
            _service_account_json(auth_uri="http://accounts.google.com/o/oauth2/auth"),
            "must have auth_uri starting with",
            id="auth_uri-http",
        ),
        pytest.param(_service_account_json(auth_uri=...), "must have auth_uri starting with", id="auth_uri-missing"),
        pytest.param(
            _service_account_json(auth_provider_x509_cert_url="https://attacker.example/oauth2/v1/certs"),
            'must have auth_provider_x509_cert_url starting with "https://www.googleapis.com/"',
            id="auth_provider_x509_cert_url-other",
        ),
        pytest.param(
            _service_account_json(auth_provider_x509_cert_url=None),
            "must have auth_provider_x509_cert_url starting with",
            id="auth_provider_x509_cert_url-null",
        ),
        pytest.param(
            _service_account_json(client_x509_cert_url="https://www.googleapis.com.attacker.example/x509/sa"),
            'must have client_x509_cert_url starting with "https://www.googleapis.com/"',
            id="client_x509_cert_url-lookalike",
        ),
        pytest.param(
            _service_account_json(client_x509_cert_url=""),
            "must have client_x509_cert_url starting with",
            id="client_x509_cert_url-empty",
        ),
        pytest.param(
            _service_account_json(universe_domain="attacker.example"),
            'must have universe_domain="googleapis.com"',
            id="universe_domain-other",
        ),
        pytest.param(
            _service_account_json(universe_domain=""), "must have universe_domain=", id="universe_domain-empty"
        ),
        pytest.param(
            _service_account_json(universe_domain=None), "must have universe_domain=", id="universe_domain-null"
        ),
    ],
)
def test_service_account_with_foreign_endpoints_fails_validation(content: str, message: str):
    with pytest.raises(ValueError, match=message):
        validate_gcp_service_account_endpoints(content)
    with pytest.raises(ValidationError, match=message):
        GcpServiceAccount(content=content)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        pytest.param(
            _service_account_json(token_uri="http://10.0.0.5/internal/admin"), "must have token_uri=", id="token_uri"
        ),
        pytest.param(
            _service_account_json(universe_domain="attacker.example"),
            "must have universe_domain=",
            id="universe_domain",
        ),
    ],
)
def test_service_account_with_foreign_endpoints_is_refused_by_the_api(
    content: str, message: str, aclient: AdminAPIClient
):
    org_id = aclient.create_organizations(body=CreateOrganizationRequest(name="foreign endpoints")).data.id
    dsn = BqDsn(
        project_id="project-one",
        dataset_id="dataset_one",
        credentials=GcpServiceAccount(content=_service_account_json()),
    )
    # model_construct skips the client-side validation of the request types.
    rejected_dsn = dsn.model_copy(
        update={"credentials": GcpServiceAccount.model_construct(type="serviceaccountinfo", content=content)}
    )
    with expect_status_code(422, detail_contains=message):
        aclient.create_datasource(body=CreateDatasourceRequest(organization_id=org_id, name="bq", dsn=rejected_dsn))

    datasource_id = aclient.create_datasource(
        body=CreateDatasourceRequest(organization_id=org_id, name="bq", dsn=dsn)
    ).data.id
    with expect_status_code(422, detail_contains=message):
        aclient.update_datasource(datasource_id=datasource_id, body=UpdateDatasourceRequest(dsn=rejected_dsn))


@pytest.mark.parametrize("token_uri", GCP_SERVICE_ACCOUNT_TOKEN_URIS)
def test_service_account_with_either_google_token_endpoint_is_accepted(token_uri: str):
    content = _service_account_json(token_uri=token_uri)

    assert validate_gcp_service_account_endpoints(content) == content
    assert GcpServiceAccount(content=content).content == content


def test_service_account_without_universe_domain_is_accepted():
    content = _service_account_json(universe_domain=...)
    assert "universe_domain" not in json.loads(content)

    assert validate_gcp_service_account_endpoints(content) == content
    assert GcpServiceAccount(content=content).content == content


@pytest.mark.parametrize("content", ["[]", '["type", "project_id", "private_key_id", "private_key", "client_email"]'])
def test_service_account_json_must_be_an_object(content: str):
    with pytest.raises(ValueError, match="must be an object"):
        validate_gcp_service_account_info_json(content)
    with pytest.raises(ValueError, match="must be an object"):
        validate_gcp_service_account_endpoints(content)


def _store_bigquery_credentials(xngin_session: Session, datasource_id: str, content: str) -> None:
    """Replaces a datasource's credentials directly in the database, bypassing the API's validation."""
    datasource = xngin_session.get_one(tables.Datasource, datasource_id)
    config = datasource.get_config()
    assert isinstance(config.dwh, settings.BqDsn)
    config.dwh = config.dwh.model_copy(
        update={
            "credentials": settings.GcpServiceAccountInfo(
                content_base64=base64.standard_b64encode(content.encode()).decode()
            )
        }
    )
    datasource.set_config(config)
    xngin_session.commit()


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(_service_account_json(token_uri="http://10.0.0.5/internal/admin"), id="token_uri"),
        pytest.param(_service_account_json(universe_domain="attacker.example"), id="universe_domain"),
    ],
)
def test_stored_service_account_with_foreign_endpoints_is_not_used(
    content: str, xngin_session: Session, aclient: AdminAPIClient
):
    org_id = aclient.create_organizations(body=CreateOrganizationRequest(name="stored foreign endpoints")).data.id
    datasource_id = aclient.create_datasource(
        body=CreateDatasourceRequest(
            organization_id=org_id,
            name="bq",
            dsn=BqDsn(
                project_id="project-one",
                dataset_id="dataset_one",
                credentials=GcpServiceAccount(content=_service_account_json()),
            ),
        )
    ).data.id
    _store_bigquery_credentials(xngin_session, datasource_id, content)

    stored = xngin_session.get_one(tables.Datasource, datasource_id).get_config().dwh
    assert isinstance(stored, settings.BqDsn)
    with pytest.raises(ValueError, match="Service account JSON must have"):
        stored.to_sqlalchemy_url()

    with expect_status_code(424, code_eq="dwh_authentication", message_eq="The service account key cannot be used."):
        aclient.inspect_datasource(datasource_id=datasource_id)

    fetched = aclient.get_datasource(datasource_id=datasource_id).data.dsn
    assert isinstance(fetched, aapi.BqDsn)
    aclient.update_datasource(
        datasource_id=datasource_id,
        body=UpdateDatasourceRequest(
            dsn=fetched.model_copy(update={"credentials": GcpServiceAccount(content=_service_account_json())})
        ),
    )
    xngin_session.expire_all()
    repaired = xngin_session.get_one(tables.Datasource, datasource_id).get_config().dwh
    assert isinstance(repaired, settings.BqDsn)
    assert repaired.to_sqlalchemy_url().host == "project-one"
