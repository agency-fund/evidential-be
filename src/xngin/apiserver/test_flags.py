import pytest

from xngin.apiserver import flags


@pytest.mark.parametrize(
    ("environment", "expected"),
    [(None, False), ("", False), ("dev", True), ("DEV", False), ("development", False), ("production", False)],
)
def test_only_an_explicit_dev_environment_is_dev(monkeypatch: pytest.MonkeyPatch, environment, expected):
    if environment is None:
        monkeypatch.delenv("ENVIRONMENT", raising=False)
    else:
        monkeypatch.setenv("ENVIRONMENT", environment)
    assert flags.is_dev_environment() is expected
