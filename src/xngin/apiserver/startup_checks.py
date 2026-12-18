"""Checks that the API server and the worker run before serving, so that a misconfigured deployment fails to start."""

import os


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
