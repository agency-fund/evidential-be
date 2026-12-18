import contextlib
import json
from collections.abc import Generator

import pytest
import sentry_sdk
import sentry_sdk.transport
from loguru import logger
from sentry_sdk.integrations.loguru import LoguruBreadcrumbHandler, LoguruEventHandler, LoguruIntegration

from xngin.apiserver.settings import Dsn
from xngin.ops import sentry

SECRET = "SUPER-SECRET-PW"


@pytest.fixture(name="init_kwargs")
def fixture_init_kwargs(monkeypatch) -> dict:
    """The arguments sentry.setup() passes to sentry_sdk.init()."""
    monkeypatch.setenv("SENTRY_DSN", "https://public@sentry.invalid/1")
    captured: dict = {}
    monkeypatch.setattr(sentry_sdk, "init", lambda **kwargs: captured.update(kwargs))
    sentry.setup()
    return captured


class _CapturingTransport(sentry_sdk.transport.Transport):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict] = []

    def capture_envelope(self, envelope) -> None:
        if (event := envelope.get_event()) is not None:
            self.events.append(event)


@contextlib.contextmanager
def _sentry_client(init_kwargs: dict) -> Generator[tuple[sentry_sdk.Scope, list[dict]]]:
    """Activates a client configured by sentry.setup(), yielding its scope and the events it sends."""
    transport = _CapturingTransport()
    client = sentry_sdk.Client(**{
        **init_kwargs,
        "transport": transport,
        "traces_sample_rate": 0.0,
        "profile_session_sample_rate": 0.0,
        # Integrations patch the process and add Loguru sinks that outlive the test.
        "integrations": [],
        "default_integrations": False,
        "auto_enabling_integrations": False,
    })
    with sentry_sdk.isolation_scope() as scope:
        scope.set_client(client)
        yield scope, transport.events
    client.close()


@pytest.fixture(name="sentry_loguru_sinks")
def fixture_sentry_loguru_sinks(init_kwargs):
    """Adds the sinks LoguruIntegration.setup_once() adds, with the formats sentry.setup() configured."""
    assert any(isinstance(integration, LoguruIntegration) for integration in init_kwargs["integrations"])
    assert LoguruIntegration.level is not None
    assert LoguruIntegration.event_level is not None
    handler_ids = [
        logger.add(
            LoguruBreadcrumbHandler(level=LoguruIntegration.level),
            level=LoguruIntegration.level,
            format=LoguruIntegration.breadcrumb_format,
        ),
        logger.add(
            LoguruEventHandler(level=LoguruIntegration.event_level),
            level=LoguruIntegration.event_level,
            format=LoguruIntegration.event_format,
        ),
    ]
    yield
    for handler_id in handler_ids:
        logger.remove(handler_id)


def test_setup_does_not_log_the_sentry_dsn(monkeypatch, records):
    monkeypatch.setenv("SENTRY_DSN", "https://public-key@sentry.invalid/1")
    monkeypatch.setattr(sentry_sdk, "init", lambda **kwargs: None)

    sentry.setup()

    assert records
    assert not [r for r in records if "public-key" in r["message"] or "public-key" in str(r["extra"])]


def test_events_do_not_contain_decrypted_warehouse_credentials(init_kwargs):
    def connect(dwh_config: Dsn):
        config = dwh_config  # none of these variable names is on the scrubber's denylist
        cfg = config.model_dump()
        raise RuntimeError(f"cannot connect to {cfg['host']}")

    dwh_config = Dsn(
        driver="postgresql+psycopg",
        host="db.example",
        port=5432,
        user="analytics",
        password=SECRET,
        dbname="dwh",
        sslmode="require",
    )

    with _sentry_client(init_kwargs) as (scope, events):
        try:
            connect(dwh_config)
        except RuntimeError:
            scope.capture_exception()

    (event,) = events
    assert "cannot connect to db.example" in json.dumps(event)
    assert SECRET not in json.dumps(event, default=repr)
    frames = event["exception"]["values"][0]["stacktrace"]["frames"]
    assert all("vars" not in frame for frame in frames)


def test_scrubber_removes_denylisted_keys_at_any_depth(init_kwargs):
    with _sentry_client(init_kwargs) as (scope, events):
        scope.set_extra(
            "task",
            {
                "payload": {"headers": [{"webhook_token": SECRET}], "password": SECRET, "webhook_auth_token": SECRET},
                "dwh": {"content_base64": SECRET},
            },
        )
        scope.add_breadcrumb(category="httplib", data={"url": "http://203.0.113.1/hook", "http.query": SECRET})
        scope.add_breadcrumb(category="httplib", data={"http.fragment": SECRET})
        scope.capture_exception(RuntimeError("boom"))

    (event,) = events
    assert len(event["breadcrumbs"]["values"]) == 2
    assert event["extra"]["task"]["payload"]["password"] != SECRET
    assert SECRET not in json.dumps(event, default=repr)


def _reject(webhook_auth_token: str):
    raise RuntimeError(f"token of {len(webhook_auth_token)} characters rejected")


def _refresh(webhook_auth_token: str):
    try:
        _reject(webhook_auth_token)
    except RuntimeError:
        logger.opt(exception=True).warning("Refresh failed, retrying")
        logger.exception("Refresh failed")


def test_logged_exceptions_reach_sentry_without_local_variables(init_kwargs, sentry_loguru_sinks):
    with _sentry_client(init_kwargs) as (_scope, events):
        _refresh(SECRET)

    (event,) = events
    assert event["logentry"]["message"] == "Refresh failed"
    assert event["exception"]["values"][0]["type"] == "RuntimeError"
    assert [crumb["message"] for crumb in event["breadcrumbs"]["values"]] == [
        "Refresh failed, retrying",
        "Refresh failed",
    ]
    assert SECRET not in json.dumps(event, default=repr)
