import sentry_sdk

from xngin.ops import sentry


def test_setup_does_not_log_the_sentry_dsn(monkeypatch, records):
    monkeypatch.setenv("SENTRY_DSN", "https://public-key@sentry.invalid/1")
    monkeypatch.setattr(sentry_sdk, "init", lambda **kwargs: None)

    sentry.setup()

    assert records
    assert not [r for r in records if "public-key" in r["message"] or "public-key" in str(r["extra"])]
