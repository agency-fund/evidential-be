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
    startup_checks,
)
from xngin.apiserver.openapi import custom_openapi, humane_operation_id
from xngin.apiserver.startup_checks import MisconfiguredError
from xngin.ops import sentry
from xngin.xsecrets import secretservice

customlogging.setup(patcher=request_context_middleware.add_request_context)
sentry.setup()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info(f"Starting server: {__name__}")

    startup_checks.disable_google_default_credentials()
    startup_checks.require_public_hostname()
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

app.openapi = lambda: custom_openapi(app)  # type: ignore[method-assign]
