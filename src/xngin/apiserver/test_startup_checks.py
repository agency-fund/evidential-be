import os

import pytest

from xngin.apiserver import startup_checks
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
