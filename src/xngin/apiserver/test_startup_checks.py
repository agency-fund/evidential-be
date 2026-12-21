import os

import pytest

from xngin.apiserver import flags, startup_checks
from xngin.apiserver.startup_checks import MisconfiguredError


@pytest.fixture(name="google_env")
def fixture_google_env(monkeypatch: pytest.MonkeyPatch):
    for name in ("GCE_METADATA_HOST", "GCE_METADATA_IP", "GOOGLE_APPLICATION_CREDENTIALS"):
        # setenv first: delenv alone records nothing to undo for a variable that was not set.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


@pytest.mark.usefixtures("google_env")
def test_google_metadata_lookups_are_pointed_at_localhost():
    startup_checks.disable_google_default_credentials()
    assert os.environ["GCE_METADATA_HOST"] == "127.0.0.1"
    assert os.environ["GCE_METADATA_IP"] == "127.0.0.1"


@pytest.mark.usefixtures("google_env")
def test_google_application_credentials_are_refused(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/path/to/service_account.json")
    with pytest.raises(MisconfiguredError, match="GOOGLE_APPLICATION_CREDENTIALS"):
        startup_checks.disable_google_default_credentials()


@pytest.mark.parametrize(
    ("environment", "hostname", "allowed"),
    [
        ("dev", "", True),
        ("dev", "localhost:8000", True),
        ("production", "api.example.org", True),
        ("production", "", False),
        (None, "", False),
    ],
)
def test_public_hostname_is_required_outside_dev(monkeypatch: pytest.MonkeyPatch, environment, hostname, allowed):
    if environment is None:
        monkeypatch.delenv("ENVIRONMENT")
    else:
        monkeypatch.setenv("ENVIRONMENT", environment)
    monkeypatch.setattr(flags, "XNGIN_PUBLIC_HOSTNAME", hostname)
    if allowed:
        startup_checks.require_public_hostname()
    else:
        with pytest.raises(MisconfiguredError, match="XNGIN_PUBLIC_HOSTNAME"):
            startup_checks.require_public_hostname()
