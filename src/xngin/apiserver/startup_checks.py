"""Checks that the API server and the worker run before serving, so that a misconfigured deployment fails to start."""

import os

from xngin.apiserver import flags


class MisconfiguredError(Exception):
    pass


def disable_google_default_credentials() -> None:
    """Keep the Google Cloud SDK from finding credentials of our own in the environment.

    Security: This service operates on behalf of customers who provide their own credentials. Pointing the SDK's GCE
    metadata service lookups at localhost, and aborting if GOOGLE_APPLICATION_CREDENTIALS is set, reduces the chance
    that an implementation bug would result in outbound requests using our privileges unintentionally.
    """
    os.environ["GCE_METADATA_HOST"] = "127.0.0.1"
    os.environ["GCE_METADATA_IP"] = "127.0.0.1"
    if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "") != "":
        raise MisconfiguredError(
            "GOOGLE_APPLICATION_CREDENTIALS environment variable is set. "
            "This should not be set on a running xngin API server or worker because it "
            "could cause the process to authenticate with the service account "
            "credentials on behalf of end-user requests. "
            "Please unset GOOGLE_APPLICATION_CREDENTIALS and try again."
        )


def require_public_hostname() -> None:
    """Outside dev environments, refuse to start unless XNGIN_PUBLIC_HOSTNAME is set.

    The hostname is used to build URLs that we send credentials to, such as the Turn webhook refresh request.
    """
    if not flags.is_dev_environment() and not flags.XNGIN_PUBLIC_HOSTNAME:
        raise MisconfiguredError(
            f"{flags.ENV_XNGIN_PUBLIC_HOSTNAME} environment variable is not set. "
            "In non-development environments this must be set to the public hostname (and optional port) of this "
            "deployment (e.g. api.example.com)."
        )
