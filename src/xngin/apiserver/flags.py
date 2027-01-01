"""Flags describes values that are read from the environment."""

import enum
import os


def is_dev_environment():
    return os.environ.get("ENVIRONMENT", "") == "dev"


def is_railway() -> bool:
    return os.environ.get("RAILWAY_SERVICE_NAME", "") != ""


def is_using_reverse_proxy() -> bool:
    """Return True if FORWARDED_ALLOW_IPS names reverse proxies whose X-Forwarded-* headers we trust."""
    return FORWARDED_ALLOW_IPS != ""


def truthy_env(env_var: str):
    """Return True if the environment variable is "true" or "1", or False otherwise."""
    return os.environ.get(env_var, "").lower() in {"true", "1"}


# Flags configuring OIDC. These are raw values; routers/auth/oidc_settings.py parses and validates them.
ENV_XNGIN_OIDC_ISSUER = "XNGIN_OIDC_ISSUER"
OIDC_ISSUER = os.environ.get(ENV_XNGIN_OIDC_ISSUER, "")
ENV_XNGIN_OIDC_CLIENT_ID = "XNGIN_OIDC_CLIENT_ID"
OIDC_CLIENT_ID = os.environ.get(ENV_XNGIN_OIDC_CLIENT_ID, "")
ENV_XNGIN_OIDC_CLIENT_SECRET = "XNGIN_OIDC_CLIENT_SECRET"  # noqa: S105
OIDC_CLIENT_SECRET = os.environ.get(ENV_XNGIN_OIDC_CLIENT_SECRET, "")
ENV_XNGIN_OIDC_REDIRECT_URI = "XNGIN_OIDC_REDIRECT_URI"
OIDC_REDIRECT_URI = os.environ.get(ENV_XNGIN_OIDC_REDIRECT_URI, "")
ENV_XNGIN_OIDC_CLAIM_MAP = "XNGIN_OIDC_CLAIM_MAP"
OIDC_CLAIM_MAP = os.environ.get(ENV_XNGIN_OIDC_CLAIM_MAP, "")

# Serves a development-only OpenID Provider at /devidp; see routers/devidp.py.
ENV_XNGIN_DEVIDP = "XNGIN_DEVIDP"
DEVIDP_ENABLED = truthy_env(ENV_XNGIN_DEVIDP)

# XNGIN_SESSION_TOKEN_KEYSET contains a keyset for encrypting session tokens and pagination tokens. This is generated
# using the `xngin-cli create-nacl-keyset` command. If set to "local", we will read from a local file (see:
# token_cryptor).
ENV_SESSION_TOKEN_KEYSET = "XNGIN_SESSION_TOKEN_KEYSET"  # noqa: S105

# Names the file containing a local keyset. This is only used in dev environments.
SESSION_TOKEN_LOCAL_KEYSET_FILE = ".xngin_session_token_keyset"  # noqa: S105

ALLOW_CONNECTING_TO_PRIVATE_IPS = truthy_env("ALLOW_CONNECTING_TO_PRIVATE_IPS")
PUBLISH_ALL_DOCS = truthy_env("XNGIN_PUBLISH_ALL_DOCS")

# Optional Postgres server for development and testing. Used extensively in unit tests.
XNGIN_DEVDWH_DSN = os.environ.get("XNGIN_DEVDWH_DSN", "")

# Optional BigQuery warehouse for development and testing. This can use ?credentials_path= syntax; that gets
# converted to inline credentials when creating a datasource. Used in integration tests.
XNGIN_DEVDWH_GCP_BQ_DSN = os.environ.get("XNGIN_DEVDWH_GCP_BQ_DSN", "")

# Optional Redshift warehouse for development and testing. Used in integration tests.
XNGIN_DEVDWH_AWS_RS_DSN = os.environ.get("XNGIN_DEVDWH_AWS_RS_DSN", "")

# Encoded service-account JSON needed for Google Sheets demo feature.
GSHEETS_DEMO_CREDS_BASE64 = os.environ.get("GSHEETS_DEMO_CREDS_BASE64", "")

# How long one block of interactions with a customer data warehouse may run in total before we stop waiting for it.
# This defends against remote warehouses, not against our own application database, which we assume does not stall.
DWH_TIMEOUT_SECS = float(os.environ.get("XNGIN_DWH_TIMEOUT_SECS", "120"))

# Settings for the field inspection endpoint, inspect_field_in_datasource.
# Seconds it may spend on the data warehouse. Also the statement_timeout on Postgres and Redshift.
INSPECT_FIELD_TIMEOUT_SECS = float(os.environ.get("XNGIN_INSPECT_FIELD_TIMEOUT_SECS", "10"))
# Seconds a stored summary is returned without recomputing it.
INSPECT_FIELD_CACHE_TTL_SECS = float(os.environ.get("XNGIN_INSPECT_FIELD_CACHE_TTL_SECS", str(24 * 60 * 60)))
# Seconds a timeout is returned without trying again.
INSPECT_FIELD_TIMEOUT_CACHE_TTL_SECS = float(os.environ.get("XNGIN_INSPECT_FIELD_TIMEOUT_CACHE_TTL_SECS", "300"))
# Seconds after a summary is computed during which requests to refresh it are ignored.
INSPECT_FIELD_MIN_REFRESH_SECS = float(os.environ.get("XNGIN_INSPECT_FIELD_MIN_REFRESH_SECS", "60"))
# BigQuery refuses, without billing, any query that would scan more bytes than this.
INSPECT_FIELD_MAX_BYTES_BILLED = int(os.environ.get("XNGIN_INSPECT_FIELD_MAX_BYTES_BILLED", str(10 * 1024**3)))
# The most string values returned for a field.
INSPECT_FIELD_MAX_EXEMPLARS = int(os.environ.get("XNGIN_INSPECT_FIELD_MAX_EXEMPLARS", "100"))
# String fields with more distinct values than this return no values.
INSPECT_FIELD_MAX_DISTINCT = int(os.environ.get("XNGIN_INSPECT_FIELD_MAX_DISTINCT", "1000"))

# Hosting providers may set hosted database URL as DATABASE_URL, so we use the same.
DATABASE_URL = os.environ.get("DATABASE_URL")

# XNGIN_PUBLIC_PROTOCOL defines the protocol clients should use on our public URL. This should always be "https",
# except in dev environments.
XNGIN_PUBLIC_PROTOCOL = os.environ.get("XNGIN_PUBLIC_PROTOCOL", "https")

# XNGIN_PUBLIC_HOSTNAME defines the base hostname (and optional port) we use when constructing URLs to send to
# external systems (such as via outbound webhooks or in generated API examples). Required outside dev
# environments; see startup_checks.py.
ENV_XNGIN_PUBLIC_HOSTNAME = "XNGIN_PUBLIC_HOSTNAME"


def default_public_hostname() -> str:
    return "example.com" if is_dev_environment() else ""


XNGIN_PUBLIC_HOSTNAME = os.environ.get(ENV_XNGIN_PUBLIC_HOSTNAME, default_public_hostname())

# XNGIN_PRODUCT_HOMEPAGE defines the homepage of the product.
XNGIN_PRODUCT_HOMEPAGE = os.environ.get("XNGIN_PRODUCT_HOMEPAGE", "https://example.com")

# XNGIN_HOSTED_DOCS_URL is the hosted API reference. When set, "/" and "/docs" redirect there instead of
# serving Swagger UI.
XNGIN_HOSTED_DOCS_URL = os.environ.get("XNGIN_HOSTED_DOCS_URL", "")

# XNGIN_SUPPORT_EMAIL defines the email address that end-users can message for support.
XNGIN_SUPPORT_EMAIL = os.environ.get("XNGIN_SUPPORT_EMAIL", "support@example.com")

LOG_SQL_APP_DB = truthy_env("LOG_SQL_APP_DB")
LOG_SQL_DWH = truthy_env("LOG_SQL_DWH")

# FORWARDED_ALLOW_IPS: comma-separated addresses or CIDR ranges of the reverse proxies whose X-Forwarded-For and
# X-Forwarded-Proto headers are trusted, or "*" to trust any peer. When unset, the headers are ignored. This is the
# variable and syntax that Uvicorn and Gunicorn use.
# Example: FORWARDED_ALLOW_IPS=10.0.0.0/8,127.0.0.1
FORWARDED_ALLOW_IPS = os.environ.get("FORWARDED_ALLOW_IPS", "")

# CORS_ALLOWED_ORIGINS: comma-separated list of frontends permitted by the CORS policy.
# In dev mode (ENVIRONMENT=dev), defaults to ["*"] for convenience.
# In all other environments this must be set explicitly; the server will refuse to start without it.
# Example: CORS_ALLOWED_ORIGINS=https://app.example.com,https://staging.example.com
_cors_env = os.environ.get("CORS_ALLOWED_ORIGINS", "")
CORS_ALLOWED_ORIGINS: list[str] = (
    [o.strip() for o in _cors_env.split(",") if o.strip()] if _cors_env else (["*"] if is_dev_environment() else [])
)


def get_public_api_base_url():
    if serving_domain := os.environ.get("RAILWAY_PUBLIC_DOMAIN"):
        return f"https://{serving_domain}"
    if (hostname := XNGIN_PUBLIC_HOSTNAME) and (proto := XNGIN_PUBLIC_PROTOCOL):
        return f"{proto}://{hostname}"
    return ""


# The base URL for this API server. This is used only to populate fields in the generated OpenAPI spec.
XNGIN_PUBLIC_API_BASE_URL = get_public_api_base_url()

# Populates the description field of the generated OpenAPI spec.
XNGIN_PUBLIC_API_DESCRIPTION = os.environ.get("XNGIN_PUBLIC_API_DESCRIPTION", "")


class LogFormat(enum.StrEnum):
    FRIENDLY = "friendly"
    STRUCTURED_RAILWAY = "structured_railway"
    DEFAULT = "default"

    @classmethod
    def from_env(cls):
        if is_railway():
            return LogFormat.STRUCTURED_RAILWAY
        if is_dev_environment():
            return LogFormat.FRIENDLY
        return LogFormat.DEFAULT


LOG_FORMAT = LogFormat.from_env()

# Identify the Railway replica and deployment that produced a log line or Sentry event. Railway sets these on
# every deployment; they are empty elsewhere.
RAILWAY_REPLICA_ID = os.environ.get("RAILWAY_REPLICA_ID", "")
RAILWAY_DEPLOYMENT_ID = os.environ.get("RAILWAY_DEPLOYMENT_ID", "")
