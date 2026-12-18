import base64
import json

from xngin.apiserver.routers.admin import admin_api_types as aapi
from xngin.apiserver.settings import BqDsn, Dsn, GcpServiceAccountInfo, RemoteDatabaseConfig

SECRET = "SUPER-SECRET-PW"


def _dsn() -> Dsn:
    return Dsn(
        driver="postgresql+psycopg",
        host="db.example",
        port=5432,
        user="analytics",
        password=SECRET,
        dbname="dwh",
        sslmode="require",
    )


def _service_account_json() -> str:
    info = {
        "type": "service_account",
        "project_id": "my-project",
        "private_key_id": "0" * 40,
        "private_key": "-----BEGIN PRIVATE " + f"KEY-----\n{SECRET}\n-----END PRIVATE KEY-----\n",
        "client_email": "sa@my-project.iam.gserviceaccount.com",
        "client_id": "1" * 21,
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
        "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
        "client_x509_cert_url": "https://www.googleapis.com/robot/v1/metadata/x509/sa",
        "universe_domain": "googleapis.com",
    }
    return json.dumps(info)


def _service_account_base64() -> str:
    return base64.b64encode(_service_account_json().encode()).decode()


def test_postgres_dsn_repr_and_str_omit_the_password():
    dsn = _dsn()
    config = RemoteDatabaseConfig(type="remote", dwh=dsn)

    for value in (dsn, config):
        assert SECRET not in repr(value)
        assert SECRET not in str(value)
        assert SECRET not in f"{value}"
    assert "db.example" in repr(dsn)
    assert dsn.password == SECRET
    assert dsn.model_dump()["password"] == SECRET
    assert dsn.to_sqlalchemy_url().password == SECRET


def test_bigquery_dsn_repr_omits_the_service_account_key():
    content = _service_account_base64()
    credentials = GcpServiceAccountInfo(content_base64=content)
    dsn = BqDsn(driver="bigquery", project_id="my-project", dataset_id="my_dataset", credentials=credentials)

    for value in (credentials, dsn):
        assert content not in repr(value)
        assert content not in str(value)
    assert "my-project" in repr(dsn)
    assert credentials.model_dump()["content_base64"] == content


def test_admin_api_credential_types_omit_their_values_from_repr():
    content = _service_account_json()
    postgres = aapi.PostgresDsn(
        host="db.example",
        port=5432,
        user="analytics",
        password=aapi.RevealedStr(value=SECRET),
        dbname="dwh",
        sslmode="require",
        search_path=None,
    )
    service_account = aapi.GcpServiceAccount(content=content)

    assert SECRET not in repr(postgres)
    # repr() escapes the JSON's newlines, so the whole document is never a substring of it.
    assert SECRET not in repr(service_account)
    assert postgres.model_dump()["password"]["value"] == SECRET
    assert service_account.model_dump()["content"] == content
