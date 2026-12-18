"""Common implementation of Sentry client configuration.

Entrypoints that want Sentry enabled when SENTRY_DSN is set can call setup().
"""

import os

from loguru import logger

from xngin.apiserver import constants, flags


def _format_without_traceback(_record) -> str:
    """Formats a log record for Sentry as its message alone.

    Loguru accepts a sink's format as a template string or as a function that returns the template to use for a
    record. To a template string it appends "\n{exception}", which renders the traceback with the values of local
    variables. It appends nothing to a function's result:

        format="{message}"                 -> "Refresh failed\nTraceback ... token = 's3cret' ..."
        format=_format_without_traceback   -> "Refresh failed"

    Sentry still receives the exception as structured data.
    """
    return "{message}"


def setup():
    """Configures Sentry if SENTRY_DSN is present."""
    sentry_dsn = os.environ.get("SENTRY_DSN")
    if not sentry_dsn:
        return
    logger.info("Setting up Sentry.")

    import sentry_sdk  # noqa: PLC0415
    from sentry_sdk import scrubber  # noqa: PLC0415
    from sentry_sdk.integrations.loguru import LoguruIntegration  # noqa: PLC0415

    denylist = [
        *scrubber.DEFAULT_DENYLIST,
        "dsn",  # command line flags
        "code",  # OIDC
        "code_verifier",  # OIDC
        "credentials_base64",  # sqlalchemy-bigquery
        "credentials_info",  # sqlalchemy-bigquery
        "database_url",  # common name of variable containing application database credentials
        "content_base64",  # settings.GcpServiceAccountInfo
        "webhook_auth_token",  # TurnJourneysChangedTask
        # Set by the HTTP client integrations on breadcrumbs and spans.
        "http.query",
        "http.fragment",
    ]
    pii_denylist = [
        *scrubber.DEFAULT_PII_DENYLIST,
        "webhook_token",
        # Header names are exposed to Sentry in a normalized form.
        constants.HEADER_WEBHOOK_TOKEN.lower().replace("-", "_"),
        "email",
    ]

    sentry_sdk.init(
        dsn=sentry_dsn,
        environment=os.environ.get("ENVIRONMENT", "local"),
        send_default_pii=False,
        include_local_variables=False,
        event_scrubber=sentry_sdk.scrubber.EventScrubber(denylist=denylist, pii_denylist=pii_denylist, recursive=True),
        # "Continuous Profiling"
        traces_sample_rate=1.0,
        profile_session_sample_rate=1.0,
        profile_lifecycle="trace",
        server_name=flags.RAILWAY_REPLICA_ID or None,
        integrations=[
            LoguruIntegration(breadcrumb_format=_format_without_traceback, event_format=_format_without_traceback)
        ],
    )
    global_scope = sentry_sdk.get_global_scope()
    global_scope.set_tag("worker_pid", os.getpid())
    if flags.RAILWAY_DEPLOYMENT_ID:
        global_scope.set_tag("railway_deployment_id", flags.RAILWAY_DEPLOYMENT_ID)
