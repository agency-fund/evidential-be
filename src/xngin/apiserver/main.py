import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from loguru import logger

from xngin.apiserver import (
    customlogging,
    database,
    exceptionhandlers,
    flags,
    middleware,
    request_context_middleware,
    routes,
)
from xngin.apiserver.openapi import custom_openapi, humane_operation_id
from xngin.apiserver.routers.auth import auth_dependencies
from xngin.ops import sentry
from xngin.xsecrets import secretservice

customlogging.setup(patcher=request_context_middleware.add_request_context)
sentry.setup()


class MisconfiguredError(Exception):
    pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info(f"Starting server: {__name__}")

    # Security: Disable the Google Cloud SDK's use of GCE metadata service by pointing it at localhost. This service
    # operates on behalf of customers who provide their own credentials. By setting these variables (and aborting if
    # GOOGLE_APPLICATION_CREDENTIALS) is set, we can reduce the chance that an implementation bug would result in
    # outbound requests using our privileges unintentionally.
    os.environ["GCE_METADATA_HOST"] = "127.0.0.1"
    os.environ["GCE_METADATA_IP"] = "127.0.0.1"
    if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "") != "":
        raise MisconfiguredError(
            "GOOGLE_APPLICATION_CREDENTIALS environment variable is set. "
            "This should not be set on a running xngin API server because it "
            "could cause the server to authenticate with the service account "
            "credentials on behalf of end-user requests. "
            "Please unset GOOGLE_APPLICATION_CREDENTIALS and try again."
        )
    if not flags.is_dev_environment() and not flags.CORS_ALLOWED_ORIGINS:
        raise MisconfiguredError(
            "CORS_ALLOWED_ORIGINS environment variable is not set. "
            "In non-development environments this must be set to a comma-separated list of "
            "allowed origins (e.g. https://frontend.example.com)."
        )

    with database.setup():
        yield


_docs_target, doc_paths_to_redirect = routes.hosted_docs_redirect_url()
app = FastAPI(
    lifespan=lifespan,
    docs_url=None if routes.LOCAL_SWAGGER_UI_PATH in doc_paths_to_redirect else routes.LOCAL_SWAGGER_UI_PATH,
    redoc_url=None,
    swagger_ui_parameters={"persistAuthorization": True},
    generate_unique_id_function=humane_operation_id,
)
exceptionhandlers.setup(app)
middleware.setup(app)
secretservice.setup()
routes.register(app)
auth_dependencies.setup(app)

app.openapi = lambda: custom_openapi(app)  # type: ignore[method-assign]
