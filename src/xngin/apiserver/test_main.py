import pytest
from starlette.testclient import TestClient

from xngin.apiserver import flags, routes
from xngin.apiserver.main import app
from xngin.apiserver.startup_checks import MisconfiguredError


def test_root_get_api(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == routes.LOCAL_SWAGGER_UI_PATH


@pytest.mark.parametrize(
    ("missing", "match"),
    [("CORS_ALLOWED_ORIGINS", "CORS_ALLOWED_ORIGINS"), ("XNGIN_PUBLIC_HOSTNAME", "XNGIN_PUBLIC_HOSTNAME")],
)
def test_server_refuses_to_start_outside_dev_without_required_settings(
    xngin_session, monkeypatch: pytest.MonkeyPatch, missing, match
):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setattr(flags, "CORS_ALLOWED_ORIGINS", ["https://app.example.org"])
    monkeypatch.setattr(flags, "XNGIN_PUBLIC_HOSTNAME", "api.example.org")
    monkeypatch.setattr(flags, missing, type(getattr(flags, missing))())
    with pytest.raises(MisconfiguredError, match=match), TestClient(app):
        pass


def test_server_starts_outside_dev_with_required_settings(xngin_session, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setattr(flags, "CORS_ALLOWED_ORIGINS", ["https://app.example.org"])
    monkeypatch.setattr(flags, "XNGIN_PUBLIC_HOSTNAME", "api.example.org")
    with TestClient(app) as client:
        assert client.get("/_healthchecks/db").status_code == 200
