"""
This module defines the internal Evidential UI-facing Admin API endpoints.
(See experiments_api.py for integrator-facing endpoints.)
"""

import json
import secrets
from collections.abc import Iterable
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal, assert_never

from fastapi import (
    APIRouter,
    Body,
    Depends,
    FastAPI,
    HTTPException,
    Path,
    Query,
    Response,
    status,
)
from humanize import precisedelta
from loguru import logger
from pydantic import BaseModel, ValidationError
from sqlalchemy import Select, delete, func, literal, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, selectinload

from xngin.apiserver import constants, flags
from xngin.apiserver.apikeys import hash_key_or_raise, make_key
from xngin.apiserver.dependencies import xngin_sync_db_session
from xngin.apiserver.dns.safe_resolve import DnsLookupError, safe_resolve
from xngin.apiserver.dwh.dwh_session import DwhSession
from xngin.apiserver.dwh.field_aliases import FieldAliases
from xngin.apiserver.dwh.inspections import create_inspect_table_response_from_table
from xngin.apiserver.exceptionhandlers import XHTTPValidationError
from xngin.apiserver.exceptions_common import DwhBytesBilledLimitError, DwhTimeoutError, LateValidationError
from xngin.apiserver.limits import (
    MAX_LENGTH_OF_EMAIL_VALUE,
    MAX_LENGTH_OF_NAME_VALUE,
    MAX_NUMBER_OF_DOMAIN_SETTINGS,
    MIN_TIME_UNTIL_NEW_END_DATE,
)
from xngin.apiserver.pagination import (
    PaginationQuery,
    SortField,
    build_next_page_token,
    paginate,
    pagination_query_params,
    unbounded_pagination_query_params,
)
from xngin.apiserver.routers.admin import admin_api_converters, admin_common, authz
from xngin.apiserver.routers.admin import admin_dependencies as adeps
from xngin.apiserver.routers.admin.admin_api_converters import (
    api_dsn_to_settings_dwh,
    convert_api_snapshot_status_to_snapshot_status,
    convert_feedback_to_summary,
    convert_snapshot_to_api_snapshot,
)
from xngin.apiserver.routers.admin.admin_api_types import (
    AddMemberToOrganizationRequest,
    AddWebhookToOrganizationRequest,
    AddWebhookToOrganizationResponse,
    ApiKeySummary,
    CreateApiKeyResponse,
    CreateDatasourceRequest,
    CreateDatasourceResponse,
    CreateDomainSettingsRequest,
    CreateFeedbackRequest,
    CreateOrganizationRequest,
    CreateOrganizationResponse,
    CreateUserRequest,
    CreateUserResponse,
    DatasourceSummary,
    DeleteExperimentDataRequest,
    DomainSettingsSummary,
    Dsn,
    EventSummary,
    FeedbackSummary,
    FieldMetadata,
    FieldSummary,
    GetDatasourceResponse,
    GetExperimentForUiResponse,
    GetOrganizationResponse,
    GetServerSettingsResponse,
    GetSnapshotResponse,
    GetUserResponse,
    InspectDatasourceResponse,
    InspectDatasourceTableResponse,
    InspectFieldResponse,
    ListApiKeysResponse,
    ListDatasourcesResponse,
    ListDomainSettingsResponse,
    ListFeedbackResponse,
    ListOrganizationEventsResponse,
    ListOrganizationsResponse,
    ListSnapshotsResponse,
    ListUsersResponse,
    ListWebhooksResponse,
    NoSummary,
    OrganizationListItem,
    OrganizationSummary,
    PatchUserRequest,
    PostgresDsn,
    RedshiftDsn,
    SignupSettings,
    SnapshotStatus,
    UpdateArmRequest,
    UpdateDatasourceRequest,
    UpdateDomainSettingsRequest,
    UpdateExperimentRequest,
    UpdateFeedbackRequest,
    UpdateOrganizationRequest,
    UpdateOrganizationWebhookRequest,
    UpdateServerSettingsRequest,
    UserDetail,
    UserSummary,
    WebhookSummary,
)
from xngin.apiserver.routers.admin.admin_common import create_organization_impl
from xngin.apiserver.routers.admin.generic_handlers import handle_delete
from xngin.apiserver.routers.auth.auth_api_types import CallerIdentity
from xngin.apiserver.routers.auth.auth_dependencies import require_user_from_token
from xngin.apiserver.routers.common_api_types import (
    CMABContextInputRequest,
    CMABExperimentSpec,
    ContextInput,
    ContextType,
    CreateExperimentRequest,
    CreateExperimentResponse,
    DwhErrorResponse,
    ExperimentAnalysisResponse,
    ExperimentsType,
    Filter,
    ListExperimentsResponse,
    MABDwhExperimentSpec,
    MABExperimentSpec,
    OnlineFrequentistExperimentSpec,
    PowerRequest,
    PowerResponse,
    PreassignedFrequentistExperimentSpec,
    Relation,
)
from xngin.apiserver.routers.common_enums import (
    DataType,
    ExperimentState,
    FeedbackTag,
    NoSummaryReason,
    SignupMode,
    StopAssignmentReason,
)
from xngin.apiserver.routers.experiments import experiments_common, experiments_common_csv
from xngin.apiserver.routers.experiments.experiments_common import (
    AbandonExperimentResult,
    make_schema_from_experiment,
    validate_power_fields_or_raise,
)
from xngin.apiserver.routers.experiments.experiments_common_csv import CsvStreamingResponse
from xngin.apiserver.routers.power_adapters import build_metric_stats, calculate_cluster_stats
from xngin.apiserver.settings import GoogleSheetsDsn, NoDwh, RemoteDatabaseConfig
from xngin.apiserver.sqla import tables
from xngin.apiserver.storage.storage_format_converters import ExperimentStorageConverter
from xngin.apiserver.worker.tq.task_payload_types import WEBHOOK_OUTBOUND_TASK_TYPE
from xngin.events.webhook_sent import WebhookSentEvent
from xngin.stats import check_power
from xngin.xsecrets import secretservice

GENERIC_SUCCESS = Response(status_code=status.HTTP_204_NO_CONTENT)
RESPONSE_CACHE_MAX_AGE_SECONDS = timedelta(minutes=15).seconds


# Describes the structure of an error raised via `raise HTTPException`.
class HTTPExceptionError(BaseModel):
    detail: str


# This defines the response codes we can expect our API to return in the normal course of operation and would be
# useful for our developers to think about.
#
# FastAPI will add a case for 422 (method argument or pydantic validation errors) automatically. 500s are
# intentionally omitted here as they (ideally) should never happen.
STANDARD_ADMIN_RESPONSES: dict[str | int, dict[str, Any]] = {
    # We return 400 when the client's request is invalid.
    "400": {"model": HTTPExceptionError, "description": "The request is invalid."},
    # We return 401 when the user presents an Authorization: header but it is not valid.
    "401": {
        "model": HTTPExceptionError,
        "description": "Authentication credentials are invalid.",
    },
    # 403s are returned by FastAPI's OpenIdConnect helper class when the Authorization: header is missing.
    # 403s are also returned by our code when the authenticated user doesn't have permission to perform the requested
    # action.
    "403": {
        "model": HTTPExceptionError,
        "description": (
            "Requester does not have sufficient privileges to perform this operation or is not authenticated."
        ),
    },
    # We return a 404 when a requested resource is not found. Authenticated users that do not have permission to know
    # whether a requested resource exists or not may also see a 404.
    "404": {
        "model": HTTPExceptionError,
        "description": "Requested content was not found.",
    },
}

VALIDATION_RESPONSE: dict[str, Any] = {
    "model": XHTTPValidationError,
    "description": "Validation error.",
}

DWH_ERROR_RESPONSES: dict[str | int, dict[str, Any]] = {
    "422": VALIDATION_RESPONSE,
    "424": {
        "model": DwhErrorResponse,
        "description": "The data warehouse failed to produce a usable response.",
    },
}


def cache_is_fresh(updated: datetime | None, ttl: timedelta = timedelta(minutes=5)) -> bool:
    return updated is not None and datetime.now(UTC) - updated < ttl


def ensure_not_last_privileged_user(session: Session, exclude_user_id: str) -> None:
    """Raises 403 if no privileged users remain after excluding the given user_id.

    Use this guard before revoking privilege from, or deleting, a user that is privileged.
    """
    remaining = session.scalar(
        select(func.count())
        .select_from(tables.User)
        .where(tables.User.is_privileged.is_(True), tables.User.id != exclude_user_id)
    )
    if not remaining:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="At least one privileged user must remain.",
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info(f"Starting router: {__name__} (prefix={router.prefix})")
    yield


@contextmanager
def clear_db_table_cache_on_error(session: Session, datasource: tables.Datasource):
    """Context manager that clears a datasource's cached table list on error."""
    try:
        yield
    except:
        datasource.clear_table_list()
        session.commit()
        raise


router = APIRouter(
    lifespan=lifespan,
    prefix=constants.API_PREFIX_V1 + "/m",
    responses=STANDARD_ADMIN_RESPONSES,
    dependencies=[
        Depends(require_user_from_token),  # All routes in this router require authentication.
        Depends(adeps.add_path_params_to_request_context),
    ],
)


def validate_webhooks(session: Session, organization_id: str, request_webhooks: list[str]) -> list[tables.Webhook]:
    # Validate webhook IDs exist and belong to organization
    validated_webhooks = []
    if request_webhooks:
        webhooks = session.scalars(
            select(tables.Webhook)
            .where(tables.Webhook.id.in_(request_webhooks))
            .where(tables.Webhook.organization_id == organization_id)
        )
        validated_webhooks = list(webhooks)
        found_webhook_ids = {w.id for w in validated_webhooks}
        missing_webhook_ids = set(request_webhooks) - found_webhook_ids
        if missing_webhook_ids:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid webhook IDs: {sorted(missing_webhook_ids)}",
            )
    return validated_webhooks


def sort_contexts_by_id_or_raise(context_defns: list[tables.Context], context_inputs: list[ContextInput]):
    context_defns = sorted(context_defns, key=lambda c: c.id)
    context_inputs = sorted(context_inputs, key=lambda c: c.context_id)

    if len(context_inputs) != len(context_defns):
        raise LateValidationError(
            f"Expected {len(context_defns)} context inputs, but got {len(context_inputs)} in "
            f"CreateCMABAssignmentRequest."
        )

    for context_input, context_def in zip(
        context_inputs,
        context_defns,
        strict=True,
    ):
        if context_input.context_id != context_def.id:
            raise LateValidationError(
                f"Context input for id {context_input.context_id} does not match expected context id {context_def.id}",
            )
        if context_def.value_type == ContextType.BINARY.value and context_input.context_value not in {0.0, 1.0}:
            raise LateValidationError(
                f"Context value for id {context_input.context_id} must be binary (0 or 1).",
            )
    return context_inputs


@router.get("/caller-identity")
def caller_identity(user: Annotated[tables.User, Depends(require_user_from_token)]) -> CallerIdentity:
    """Returns basic metadata about the authenticated caller of this method."""
    return CallerIdentity(
        email=user.email,
        iss=user.iss or "",
        sub=user.sub or "",
        hd="",
        is_privileged=user.is_privileged,
    )


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(require_user_from_token)],
):
    """Invalidates all previously created session tokens."""
    user.last_logout = datetime.now(UTC)
    session.commit()
    return GENERIC_SUCCESS


@router.post("/users")
def create_user(
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    _user: Annotated[tables.User, Depends(adeps.privileged_caller)],
    body: Annotated[CreateUserRequest, Body(...)],
) -> CreateUserResponse:
    """Creates a User record by email. Privileged users only.

    Idempotent: if a user with the given email already exists, the existing user's id is returned
    and nothing else is changed. Newly-created users have `is_privileged=false` and no organization
    memberships. When they next sign in via OIDC, the existing user record is bound to their OIDC
    identity automatically.
    """
    user = admin_common.find_or_create_user_by_email(session, body.email)
    session.commit()
    return CreateUserResponse(id=user.id)


@router.get("/users")
def list_users(
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(adeps.privileged_caller)],
    pagination: Annotated[PaginationQuery, Depends(pagination_query_params)],
    email_contains: Annotated[
        str | None,
        Query(
            max_length=MAX_LENGTH_OF_EMAIL_VALUE,
            description="Optional case-insensitive substring filter on the user's email address.",
        ),
    ] = None,
    scope: Annotated[
        Literal["all", "mine"],
        Query(
            description=(
                "`all` (default) returns every user in the system. `mine` returns only users that share "
                "at least one organization with the caller."
            )
        ),
    ] = "all",
) -> ListUsersResponse:
    """Lists users in the system. Privileged users only.

    Sorted by email ascending.
    """
    stmt = select(tables.User).options(selectinload(tables.User.organizations))
    if scope == "mine":
        callers_org_ids = (
            select(tables.UserOrganization.organization_id).where(tables.UserOrganization.user_id == user.id).subquery()
        )
        stmt = stmt.where(
            tables.User.id.in_(
                select(tables.UserOrganization.user_id).where(
                    tables.UserOrganization.organization_id.in_(select(callers_org_ids))
                )
            )
        )
    if email_contains:
        stmt = stmt.where(tables.User.email.icontains(email_contains, autoescape=True))

    ordering = [
        SortField(column=tables.User.email, attr="email", direction="asc"),
        SortField(column=tables.User.id, attr="id", direction="asc"),
    ]
    stmt = paginate(stmt, ordering, pagination)
    rows = list(session.scalars(stmt))
    rows, next_page_token = build_next_page_token(rows, pagination.page_size, ordering)

    return ListUsersResponse(
        items=[
            UserDetail(
                id=u.id,
                email=u.email,
                is_privileged=u.is_privileged,
                organizations=[
                    OrganizationSummary(id=o.id, name=o.name) for o in sorted(u.organizations, key=lambda o: o.name)
                ],
                last_logout=u.last_logout,
                has_logged_in=u.iss is not None,
                created_at=u.created_at,
            )
            for u in rows
        ],
        next_page_token=next_page_token,
    )


@router.get("/users/{user_id}")
def get_user(
    target: Annotated[tables.User, Depends(adeps.privileged_target_user)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
) -> GetUserResponse:
    """Fetches details for a single user, including the organizations they belong to.

    Privileged users only. Each returned organization carries summary counts (number of users,
    number of experiments), matching the shape used on the organizations list page.
    """
    membership_rows = (
        session.execute(
            select(tables.UserOrganization, tables.Organization)
            .join(tables.Organization, tables.UserOrganization.organization_id == tables.Organization.id)
            .where(tables.UserOrganization.user_id == target.id)
            .order_by(tables.Organization.name)
        )
    ).all()
    org_ids = [org.id for _, org in membership_rows]
    user_counts: dict[str, int] = {}
    experiment_counts: dict[str, int] = {}
    if org_ids:
        user_count_rows = session.execute(
            select(tables.UserOrganization.organization_id, func.count())
            .where(tables.UserOrganization.organization_id.in_(org_ids))
            .group_by(tables.UserOrganization.organization_id)
        )
        user_counts = {org_id: count for org_id, count in user_count_rows}

        experiment_count_rows = session.execute(
            select(tables.Datasource.organization_id, func.count(tables.Experiment.id))
            .join(tables.Experiment, tables.Experiment.datasource_id == tables.Datasource.id)
            .where(tables.Datasource.organization_id.in_(org_ids))
            .group_by(tables.Datasource.organization_id)
        )
        experiment_counts = {org_id: count for org_id, count in experiment_count_rows}

    return GetUserResponse(
        id=target.id,
        email=target.email,
        is_privileged=target.is_privileged,
        organizations=[
            OrganizationListItem(
                id=org.id,
                name=org.name,
                created_at=org.created_at,
                user_count=user_counts.get(org.id, 0),
                experiment_count=experiment_counts.get(org.id, 0),
                joined_at=membership.created_at,
            )
            for membership, org in membership_rows
        ],
        last_logout=target.last_logout,
        has_logged_in=target.iss is not None,
        created_at=target.created_at,
    )


@router.patch("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def patch_user(
    target: Annotated[tables.User, Depends(adeps.privileged_target_user)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    body: Annotated[PatchUserRequest, Body(...)],
):
    """Updates a user's properties. Privileged users only.

    Currently only supports updating `is_privileged`. Revoking privilege from the last privileged
    user in the system is rejected with a 400.
    """
    if body.is_privileged is not None:
        if target.is_privileged and not body.is_privileged:
            ensure_not_last_privileged_user(session, target.id)
        target.is_privileged = body.is_privileged

    session.commit()
    return GENERIC_SUCCESS


@router.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_user(
    target: Annotated[tables.User, Depends(adeps.privileged_target_user)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(adeps.privileged_caller)],
):
    """Deletes a user. Privileged users only.

    Cascades to remove all organization memberships. Rejects deleting yourself, and rejects deleting
    the last privileged user in the system.
    """
    if target.id == user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You cannot delete yourself.",
        )

    # Defense-in-depth: under normal flow, the privilege requirement + the self-delete check above guarantee
    # this can't be the last privileged user (deleting the last priv user would require being them,
    # and self-delete is blocked). Kept in case those checks are reordered or relaxed in the future.
    if target.is_privileged:
        ensure_not_last_privileged_user(session, target.id)

    session.delete(target)
    session.commit()
    return GENERIC_SUCCESS


@router.get("/server-settings")
def get_server_settings(
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    _user: Annotated[tables.User, Depends(adeps.privileged_caller)],
) -> GetServerSettingsResponse:
    """Returns the installation-wide settings.

    Privileged users only. Settings that have never been changed have their default values, and `updated_at` is
    null.
    """
    settings = session.get(tables.ServerSettings, tables.SERVER_SETTINGS_ID)
    return GetServerSettingsResponse(
        signup=SignupSettings(mode=SignupMode(settings.signup_mode) if settings else SignupMode.EXISTING),
        updated_at=settings.updated_at if settings else None,
    )


@router.patch("/server-settings", status_code=status.HTTP_204_NO_CONTENT)
def update_server_settings(
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(adeps.privileged_caller)],
    body: Annotated[UpdateServerSettingsRequest, Body(...)],
):
    """Updates the installation-wide settings.

    Privileged users only.
    """
    if body.signup is None:
        return GENERIC_SUCCESS

    previous = session.get(tables.ServerSettings, tables.SERVER_SETTINGS_ID)
    old_mode = SignupMode(previous.signup_mode) if previous else SignupMode.EXISTING
    if body.signup.mode == old_mode:
        return GENERIC_SUCCESS
    session.execute(
        pg_insert(tables.ServerSettings)
        .values(id=tables.SERVER_SETTINGS_ID, signup_mode=body.signup.mode)
        .on_conflict_do_update(
            index_elements=[tables.ServerSettings.id],
            set_={"signup_mode": body.signup.mode, "updated_at": func.now()},
        )
    )
    session.commit()

    logger.info(f"Sign-up mode changed by user {user.id}: {old_mode} -> {body.signup.mode}")
    return GENERIC_SUCCESS


def _domain_settings_summary(domain_settings: tables.DomainSettings) -> DomainSettingsSummary:
    return DomainSettingsSummary(
        id=domain_settings.id,
        domain=domain_settings.domain,
        allow_signup=domain_settings.allow_signup,
    )


@router.get("/domain-settings")
def list_domain_settings(
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    _user: Annotated[tables.User, Depends(adeps.privileged_caller)],
) -> ListDomainSettingsResponse:
    """Lists the settings for each email address domain, sorted by domain.

    Privileged users only.
    """
    rows = session.scalars(select(tables.DomainSettings).order_by(tables.DomainSettings.domain))
    return ListDomainSettingsResponse(items=[_domain_settings_summary(row) for row in rows])


@router.post("/domain-settings")
def create_domain_settings(
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(adeps.privileged_caller)],
    body: Annotated[CreateDomainSettingsRequest, Body(...)],
) -> DomainSettingsSummary:
    """Creates the settings for an email address domain.

    Privileged users only. Each domain may have only one set of settings; creating a second returns 409.
    """
    count = session.scalar(select(func.count()).select_from(tables.DomainSettings)) or 0
    if count >= MAX_NUMBER_OF_DOMAIN_SETTINGS:
        raise LateValidationError(f"At most {MAX_NUMBER_OF_DOMAIN_SETTINGS} domains may have settings.")
    created_id = session.scalar(
        pg_insert(tables.DomainSettings)
        .values(id=tables.domain_settings_id_factory(), domain=body.domain, allow_signup=body.allow_signup)
        .on_conflict_do_nothing(index_elements=[tables.DomainSettings.domain])
        .returning(tables.DomainSettings.id)
    )
    if created_id is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=f"The domain {body.domain} already has settings."
        )
    session.commit()

    logger.info(f"Domain settings for {body.domain} created by user {user.id}: allow_signup={body.allow_signup}")
    return _domain_settings_summary(session.get_one(tables.DomainSettings, created_id))


def _domain_settings_or_404(session: Session, domain_settings_id: str) -> tables.DomainSettings:
    domain_settings = session.get(tables.DomainSettings, domain_settings_id)
    if domain_settings is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Domain settings not found.")
    return domain_settings


@router.patch("/domain-settings/{domain_settings_id}", status_code=status.HTTP_204_NO_CONTENT)
def update_domain_settings(
    domain_settings_id: str,
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(adeps.privileged_caller)],
    body: Annotated[UpdateDomainSettingsRequest, Body(...)],
):
    """Updates the settings for an email address domain.

    Privileged users only. Fields that are absent are left unchanged.
    """
    domain_settings = _domain_settings_or_404(session, domain_settings_id)
    if body.allow_signup is None or body.allow_signup == domain_settings.allow_signup:
        return GENERIC_SUCCESS
    domain_settings.allow_signup = body.allow_signup
    session.commit()

    logger.info(
        f"Domain settings for {domain_settings.domain} updated by user {user.id}: "
        f"allow_signup={domain_settings.allow_signup}"
    )
    return GENERIC_SUCCESS


@router.delete("/domain-settings/{domain_settings_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_domain_settings(
    domain_settings_id: str,
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(adeps.privileged_caller)],
    allow_missing: Annotated[
        bool,
        Query(description="When true, return a 204 even if the resource does not exist."),
    ] = False,
):
    """Deletes the settings for an email address domain.

    Privileged users only.
    """
    domain_settings = session.get(tables.DomainSettings, domain_settings_id)
    if domain_settings is None:
        if allow_missing:
            return GENERIC_SUCCESS
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Domain settings not found.")
    domain = domain_settings.domain
    session.delete(domain_settings)
    session.commit()

    logger.info(f"Domain settings for {domain} deleted by user {user.id}")
    return GENERIC_SUCCESS


@router.get(
    "/organizations/{organization_id}/datasources/{datasource_id}/experiments/{experiment_id}/snapshots/{snapshot_id}"
)
def get_snapshot(
    snapshot: Annotated[tables.Snapshot, Depends(adeps.snapshot)],
) -> GetSnapshotResponse:
    """Fetches a snapshot by ID."""
    return GetSnapshotResponse(snapshot=convert_snapshot_to_api_snapshot(snapshot))


@router.get("/organizations/{organization_id}/datasources/{datasource_id}/experiments/{experiment_id}/snapshots")
def list_snapshots(
    experiment: Annotated[tables.Experiment, Depends(adeps.org_experiment)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    pagination: Annotated[PaginationQuery, Depends(unbounded_pagination_query_params)],
    status_: Annotated[
        list[SnapshotStatus] | None,
        Query(
            alias="status",
            description="Filter the returned snapshots to only those of this status. May be specified multiple times.",
        ),
    ] = None,
) -> ListSnapshotsResponse:
    """Lists snapshots for an experiment, ordered by timestamp."""
    query = select(tables.Snapshot).where(tables.Snapshot.experiment_id == experiment.id)
    if status_:
        query = query.where(
            tables.Snapshot.status.in_([convert_api_snapshot_status_to_snapshot_status(s) for s in status_])
        )
    ordering = [
        SortField.timestamp(
            column=tables.Snapshot.updated_at,
            attr="updated_at",
            direction="desc",
        ),
        SortField(column=tables.Snapshot.id, attr="id", direction="desc"),
    ]
    query = paginate(query, ordering, pagination)
    snapshots = list(session.scalars(query))
    snapshots, next_page_token = build_next_page_token(snapshots, pagination.page_size, ordering)

    latest_failure = session.scalar(
        select(tables.Snapshot.updated_at)
        .where(tables.Snapshot.experiment_id == experiment.id)
        .where(tables.Snapshot.status == convert_api_snapshot_status_to_snapshot_status(SnapshotStatus.FAILED))
        .order_by(tables.Snapshot.updated_at.desc())
        .limit(1)
    )

    return ListSnapshotsResponse(
        items=[convert_snapshot_to_api_snapshot(snapshot) for snapshot in snapshots],
        latest_failure=latest_failure,
        next_page_token=next_page_token,
    )


@router.delete(
    "/organizations/{organization_id}/datasources/{datasource_id}/experiments/{experiment_id}/snapshots/{snapshot_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_snapshot(
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(require_user_from_token)],
    organization_id: Annotated[str, Path()],
    datasource_id: Annotated[str, Path()],
    experiment_id: Annotated[str, Path()],
    snapshot_id: Annotated[str, Path()],
    allow_missing: Annotated[
        bool,
        Query(description="When true, return a 204 even if the resource does not exist."),
    ] = False,
):
    """Deletes a snapshot."""
    resource_query = (
        select(tables.Snapshot)
        .join(tables.Experiment, tables.Snapshot.experiment_id == tables.Experiment.id)
        .join(tables.Datasource, tables.Experiment.datasource_id == tables.Datasource.id)
        .where(
            tables.Datasource.organization_id == organization_id,
            tables.Experiment.datasource_id == datasource_id,
            tables.Snapshot.experiment_id == experiment_id,
            tables.Snapshot.id == snapshot_id,
        )
    )
    response = handle_delete(
        session, allow_missing, authz.is_user_authorized_on_datasource(user, datasource_id), resource_query
    )
    session.commit()
    return response


@router.get("/organizations")
def list_organizations(
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(require_user_from_token)],
    pagination: Annotated[PaginationQuery, Depends(pagination_query_params)],
    scope: Annotated[
        Literal["mine", "all"],
        Query(
            description=(
                "`mine` (default) returns organizations the caller is a member of. `all` returns every "
                "organization in the system and requires the caller to be privileged."
            )
        ),
    ] = "mine",
    name_contains: Annotated[
        str | None,
        Query(
            max_length=MAX_LENGTH_OF_NAME_VALUE,
            description="Optional case-insensitive substring filter on the organization's name.",
        ),
    ] = None,
    include_stats: Annotated[
        bool,
        Query(
            description=(
                "When true, populate `user_count` and `experiment_count` on each item. When false "
                "(the default), those fields are returned as null."
            )
        ),
    ] = False,
) -> ListOrganizationsResponse:
    """Returns the list of organizations the caller can see, scoped by the `scope` query param.

    Sorted by name ascending.
    """
    if scope == "all":
        adeps.raise_unless_privileged(user)
        stmt = select(tables.Organization)
    else:
        stmt = select(tables.Organization).join(tables.Organization.users).where(tables.User.id == user.id)

    if name_contains:
        stmt = stmt.where(tables.Organization.name.icontains(name_contains, autoescape=True))

    ordering = [
        SortField(column=tables.Organization.name, attr="name", direction="asc"),
        SortField(column=tables.Organization.id, attr="id", direction="asc"),
    ]
    stmt = paginate(stmt, ordering, pagination)
    rows = list(session.scalars(stmt))
    rows, next_page_token = build_next_page_token(rows, pagination.page_size, ordering)

    user_counts: dict[str, int] = {}
    experiment_counts: dict[str, int] = {}
    if include_stats and rows:
        org_ids = [o.id for o in rows]
        user_count_rows = session.execute(
            select(tables.UserOrganization.organization_id, func.count())
            .where(tables.UserOrganization.organization_id.in_(org_ids))
            .group_by(tables.UserOrganization.organization_id)
        )
        user_counts = {org_id: count for org_id, count in user_count_rows}

        experiment_count_rows = session.execute(
            select(tables.Datasource.organization_id, func.count(tables.Experiment.id))
            .join(tables.Experiment, tables.Experiment.datasource_id == tables.Datasource.id)
            .where(tables.Datasource.organization_id.in_(org_ids))
            .group_by(tables.Datasource.organization_id)
        )
        experiment_counts = {org_id: count for org_id, count in experiment_count_rows}

    return ListOrganizationsResponse(
        items=[
            OrganizationListItem(
                id=org.id,
                name=org.name,
                created_at=org.created_at,
                user_count=user_counts.get(org.id, 0) if include_stats else None,
                experiment_count=experiment_counts.get(org.id, 0) if include_stats else None,
            )
            for org in rows
        ],
        next_page_token=next_page_token,
    )


@router.post("/organizations")
def create_organizations(
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(require_user_from_token)],
    body: Annotated[CreateOrganizationRequest, Body(...)],
) -> CreateOrganizationResponse:
    """Creates a new organization.

    Any authenticated user may create an organization. The creator is automatically added as a
    member of the new organization.
    """
    organization = create_organization_impl(session, user, body.name)
    session.commit()

    return CreateOrganizationResponse(id=organization.id)


@router.post("/organizations/{organization_id}/webhooks")
def add_webhook_to_organization(
    organization: Annotated[tables.Organization, Depends(adeps.organization)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    body: Annotated[AddWebhookToOrganizationRequest, Body(...)],
) -> AddWebhookToOrganizationResponse:
    """Adds a Webhook to an organization."""
    auth_token, webhook = admin_common.create_webhook_impl(session, organization.id, body)
    session.commit()

    return AddWebhookToOrganizationResponse(
        id=webhook.id,
        direction=webhook.direction,
        type=webhook.type,
        name=webhook.name,
        url=webhook.url,
        auth_token=auth_token,
    )


@router.get("/organizations/{organization_id}/webhooks")
def list_organization_webhooks(
    organization: Annotated[tables.Organization, Depends(adeps.organization)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
) -> ListWebhooksResponse:
    """Lists all the webhooks for an organization."""
    stmt = (
        select(tables.Webhook)
        .where(tables.Webhook.organization_id == organization.id)
        .order_by(tables.Webhook.name, tables.Webhook.id)
    )
    webhooks = session.scalars(stmt)

    # Convert webhooks to WebhookSummary objects
    webhook_summaries = convert_webhooks_to_webhooksummaries(webhooks)

    return ListWebhooksResponse(items=webhook_summaries)


def convert_webhooks_to_webhooksummaries(webhooks: Iterable[tables.Webhook]) -> list[WebhookSummary]:
    return [
        WebhookSummary(
            id=webhook.id,
            direction=webhook.direction,
            type=webhook.type,
            name=webhook.name,
            url=webhook.url,
            auth_token=webhook.auth_token,
        )
        for webhook in webhooks
    ]


@router.patch(
    "/organizations/{organization_id}/webhooks/{webhook_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def update_organization_webhook(
    webhook: Annotated[tables.Webhook, Depends(adeps.webhook)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    body: Annotated[UpdateOrganizationWebhookRequest, Body(...)],
):
    """Updates a webhook's name and URL in an organization."""
    webhook.name = body.name
    webhook.url = body.url
    session.commit()
    return GENERIC_SUCCESS


@router.post(
    "/organizations/{organization_id}/webhooks/{webhook_id}/authtoken",
    status_code=status.HTTP_204_NO_CONTENT,
)
def regenerate_webhook_auth_token(
    webhook: Annotated[tables.Webhook, Depends(adeps.webhook)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
):
    """Regenerates the auth token for a webhook in an organization."""
    webhook.auth_token = secrets.token_hex(16)
    session.commit()
    return GENERIC_SUCCESS


@router.delete(
    "/organizations/{organization_id}/webhooks/{webhook_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_webhook_from_organization(
    organization_id: str,
    webhook_id: str,
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(require_user_from_token)],
    allow_missing: Annotated[
        bool,
        Query(description="When true, return a 204 even if the resource does not exist."),
    ] = False,
):
    """Removes a Webhook from an organization."""
    resource_query = select(tables.Webhook).where(
        tables.Webhook.organization_id == organization_id,
        tables.Webhook.id == webhook_id,
    )
    response = handle_delete(
        session,
        allow_missing,
        authz.is_user_authorized_on_organization(user, organization_id),
        resource_query,
    )
    session.commit()
    return response


@router.get("/organizations/{organization_id}/events")
def list_organization_events(
    organization: Annotated[tables.Organization, Depends(adeps.organization)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    pagination: Annotated[PaginationQuery, Depends(pagination_query_params)],
) -> ListOrganizationEventsResponse:
    """Returns events in an organization, newest first."""
    stmt = select(tables.Event).where(tables.Event.organization_id == organization.id)
    ordering = [
        SortField.timestamp(
            column=tables.Event.created_at,
            attr="created_at",
            direction="desc",
        ),
        SortField(column=tables.Event.id, attr="id", direction="desc"),
    ]
    stmt = paginate(stmt, ordering, pagination)
    events = list(session.scalars(stmt))
    events, next_page_token = build_next_page_token(events, pagination.page_size, ordering)

    event_summaries = convert_events_to_eventsummaries(events)
    return ListOrganizationEventsResponse(items=event_summaries, next_page_token=next_page_token)


def convert_events_to_eventsummaries(events: list[tables.Event]) -> list[EventSummary]:
    event_summaries = []
    for event in events:
        data = event.get_data()
        event_summaries.append(
            EventSummary(
                id=event.id,
                created_at=event.created_at,
                type=event.type,
                summary=data.summarize(),
                link=data.link(),
                details=data.sanitize().model_dump(),
                status_icon=data.status_icon(),
            )
        )
    return event_summaries


@router.post(
    "/organizations/{organization_id}/events/{event_id}/resend",
    status_code=status.HTTP_204_NO_CONTENT,
)
def resend_organization_event(
    event: Annotated[tables.Event, Depends(adeps.event)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
):
    """Re-enqueues the outbound webhook task that produced a webhook.sent event."""
    data = event.get_data()
    if not isinstance(data, WebhookSentEvent):
        # Only webhook.sent events can be resent.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Event type cannot be resent.")
    session.add(
        tables.Task(
            task_type=WEBHOOK_OUTBOUND_TASK_TYPE,
            payload=data.request.model_dump(),
        )
    )
    session.commit()
    return GENERIC_SUCCESS


FEEDBACK_ORDERING = [
    SortField.timestamp(column=tables.Feedback.created_at, attr="created_at", direction="desc"),
    SortField(column=tables.Feedback.id, attr="id", direction="desc"),
]

type FeedbackResolvedFilter = Annotated[
    bool | None,
    Query(description="When present, returns only feedback that is resolved (true) or not resolved (false)."),
]


def _list_feedback(
    session: Session,
    stmt: Select[tuple[tables.Feedback]],
    pagination: PaginationQuery,
    resolved: bool | None,
) -> ListFeedbackResponse:
    """Applies the resolved filter and pagination to a query for feedback, and converts the results."""
    if resolved is not None:
        stmt = stmt.where(
            tables.Feedback.resolved_at.is_not(None) if resolved else tables.Feedback.resolved_at.is_(None)
        )
    stmt = stmt.options(selectinload(tables.Feedback.user), selectinload(tables.Feedback.organization))
    stmt = paginate(stmt, FEEDBACK_ORDERING, pagination)
    rows = list(session.scalars(stmt))
    rows, next_page_token = build_next_page_token(rows, pagination.page_size, FEEDBACK_ORDERING)
    return ListFeedbackResponse(
        items=[convert_feedback_to_summary(fb) for fb in rows],
        next_page_token=next_page_token,
    )


@router.post("/organizations/{organization_id}/feedback")
def create_feedback(
    organization: Annotated[tables.Organization, Depends(adeps.organization)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(require_user_from_token)],
    body: Annotated[CreateFeedbackRequest, Body(...)],
) -> FeedbackSummary:
    """Sends feedback, or a request for help, from an organization. Any member of the organization may send feedback."""
    feedback = tables.Feedback(
        organization_id=organization.id,
        user_id=user.id,
        text=body.text,
        tags=sorted([tag.value for tag in body.tags]),
    )
    session.add(feedback)
    session.commit()
    session.refresh(feedback)
    return convert_feedback_to_summary(feedback)


@router.get("/organizations/{organization_id}/feedback")
def list_organization_feedback(
    organization: Annotated[tables.Organization, Depends(adeps.organization)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    _caller: Annotated[tables.User, Depends(adeps.privileged_caller)],
    pagination: Annotated[PaginationQuery, Depends(pagination_query_params)],
    resolved: FeedbackResolvedFilter = None,
) -> ListFeedbackResponse:
    """Lists the feedback in an organization, newest first.

    Privileged users only.
    """
    stmt = select(tables.Feedback).where(tables.Feedback.organization_id == organization.id)
    return _list_feedback(session, stmt, pagination, resolved)


@router.get("/feedback")
def list_all_feedback(
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    _caller: Annotated[tables.User, Depends(adeps.privileged_caller)],
    pagination: Annotated[PaginationQuery, Depends(pagination_query_params)],
    resolved: FeedbackResolvedFilter = None,
    organization_id: Annotated[
        str | None,
        Query(description="When present, returns only feedback sent from this organization."),
    ] = None,
    tag: Annotated[
        FeedbackTag | None,
        Query(description="When present, returns only feedback that has this tag."),
    ] = None,
    untagged: Annotated[
        bool,
        Query(description="When true, returns only feedback that has no tags."),
    ] = False,
) -> ListFeedbackResponse:
    """Lists the feedback from all organizations, newest first.

    Privileged users only.
    """
    if tag is not None and untagged:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Cannot specify a tag and set untagged to true at the same time.",
        )
    stmt = select(tables.Feedback)
    if organization_id is not None:
        stmt = stmt.where(tables.Feedback.organization_id == organization_id)
    if tag is not None:
        stmt = stmt.where(tables.Feedback.tags.contains([tag.value]))
    if untagged:
        stmt = stmt.where(func.cardinality(tables.Feedback.tags) == 0)
    return _list_feedback(session, stmt, pagination, resolved)


@router.patch(
    "/organizations/{organization_id}/feedback/{feedback_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def update_feedback(
    feedback: Annotated[tables.Feedback, Depends(adeps.feedback)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    body: Annotated[UpdateFeedbackRequest, Body(...)],
):
    """Marks feedback resolved or not resolved.

    Privileged users only. Resolving feedback that is already resolved keeps the original resolved time.
    """
    if not body.resolved:
        feedback.resolved_at = None
    elif feedback.resolved_at is None:
        feedback.resolved_at = datetime.now(UTC)
    session.commit()
    return GENERIC_SUCCESS


@router.delete(
    "/organizations/{organization_id}/feedback/{feedback_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_feedback(
    feedback_id: str,
    organization: Annotated[tables.Organization, Depends(adeps.organization)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    _caller: Annotated[tables.User, Depends(adeps.privileged_caller)],
    allow_missing: Annotated[
        bool,
        Query(description="If true, return a 204 even if the resource does not exist."),
    ] = False,
):
    """Deletes feedback.

    Privileged users only.
    """
    resource_query = select(tables.Feedback).where(
        tables.Feedback.organization_id == organization.id,
        tables.Feedback.id == feedback_id,
    )
    response = handle_delete(session, allow_missing, select(literal(True)), resource_query)
    session.commit()
    return response


@router.post("/organizations/{organization_id}/members", status_code=status.HTTP_204_NO_CONTENT)
def add_member_to_organization(
    organization: Annotated[tables.Organization, Depends(adeps.organization_with_members)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    body: Annotated[AddMemberToOrganizationRequest, Body(...)],
):
    """Adds a new member to an organization.

    The authenticated user must be part of the organization to add members.
    """
    new_user = admin_common.find_or_create_user_by_email(session, body.email)
    if new_user in organization.users:
        session.commit()
        return GENERIC_SUCCESS
    organization.users.append(new_user)
    session.commit()
    return GENERIC_SUCCESS


@router.delete(
    "/organizations/{organization_id}/members/{user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def remove_member_from_organization(
    organization_id: str,
    user_id: str,
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(require_user_from_token)],
    allow_missing: Annotated[
        bool,
        Query(description="When true, return a 204 even if the resource does not exist."),
    ] = False,
):
    """Removes a member from an organization.

    The authenticated user must be part of the organization to remove members. Privileged users may
    remove members from any organization. A user cannot remove themselves from an organization.
    """
    if user_id == user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You cannot remove yourself from an organization.",
        )

    resource_query = select(tables.UserOrganization).where(
        tables.UserOrganization.organization_id == organization_id,
        tables.UserOrganization.user_id == user_id,
    )
    is_authorized = (
        select(literal(True)) if user.is_privileged else authz.is_user_authorized_on_organization(user, organization_id)
    )
    response = handle_delete(session, allow_missing, is_authorized, resource_query)
    session.commit()
    return response


@router.patch("/organizations/{organization_id}")
def update_organization(
    organization: Annotated[tables.Organization, Depends(adeps.organization)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    body: Annotated[UpdateOrganizationRequest, Body(...)],
):
    """Updates an organization's properties.

    The authenticated user must be a member of the organization.
    Currently only supports updating the organization name.
    """
    if body.name is not None:
        organization.name = body.name

    session.commit()
    return GENERIC_SUCCESS


@router.get("/organizations/{organization_id}")
def get_organization(
    organization: Annotated[tables.Organization, Depends(adeps.organization)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
) -> GetOrganizationResponse:
    """Returns detailed information about a specific organization.

    The authenticated user must be a member of the organization.
    """
    users_stmt = (
        select(tables.User)
        .join(tables.UserOrganization)
        .filter(tables.UserOrganization.organization_id == organization.id)
    )
    users = session.scalars(users_stmt)

    datasources_stmt = select(tables.Datasource).filter(tables.Datasource.organization_id == organization.id)
    datasources = session.scalars(datasources_stmt)

    return GetOrganizationResponse(
        id=organization.id,
        name=organization.name,
        users=[
            UserSummary(id=u.id, email=u.email, is_privileged=u.is_privileged)
            for u in sorted(users, key=lambda x: x.email)
        ],
        datasources=[
            DatasourceSummary(
                id=ds.id,
                name=ds.name,
                driver=ds.get_config().dwh.driver,
                type=ds.get_config().type,
                # Nit: Redundant in this response
                organization_id=ds.organization_id,
                organization_name=organization.name,
            )
            for ds in sorted(datasources, key=lambda x: x.name)
        ],
    )


@router.get("/organizations/{organization_id}/datasources")
def list_organization_datasources(
    organization: Annotated[tables.Organization, Depends(adeps.organization)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(require_user_from_token)],
) -> ListDatasourcesResponse:
    """Returns a list of datasources accessible to the authenticated user for an org."""
    experiment_count = (
        select(tables.Experiment.datasource_id, func.count().label("experiment_count"))
        .group_by(tables.Experiment.datasource_id)
        .subquery()
    )
    stmt = (
        select(tables.Datasource)
        .join(tables.Organization)
        .join(tables.Organization.users)
        .outerjoin(experiment_count, tables.Datasource.id == experiment_count.c.datasource_id)
        .where(tables.User.id == user.id)
        .where(tables.Organization.id == organization.id)
        .order_by(
            func.coalesce(experiment_count.c.experiment_count, 0).desc(),
            tables.Datasource.name.asc(),
        )
    )

    datasources = session.scalars(stmt)

    def convert_ds_to_summary(ds: tables.Datasource) -> DatasourceSummary:
        config = ds.get_config()
        return DatasourceSummary(
            id=ds.id,
            name=ds.name,
            driver=config.dwh.driver,
            type=config.type,
            organization_id=ds.organization_id,
            organization_name=ds.organization.name,
        )

    return ListDatasourcesResponse(items=[convert_ds_to_summary(ds) for ds in datasources])


@router.post(
    "/datasources",
    responses=DWH_ERROR_RESPONSES,
)
def create_datasource(
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(require_user_from_token)],
    body: Annotated[CreateDatasourceRequest, Body(...)],
    connectivity_check: Annotated[
        bool,
        Query(description="When true, validate datasource connectivity before creation."),
    ] = False,
) -> CreateDatasourceResponse:
    """Creates a new datasource for the specified organization."""
    org = adeps.load_organization_or_raise(session, user, body.organization_id)
    if body.dsn.type == "google_sheets":
        adeps.raise_unless_privileged(user)

    raise_unless_safe_hostname(body.dsn)

    config = RemoteDatabaseConfig(type="remote", dwh=api_dsn_to_settings_dwh(body.dsn))
    if connectivity_check and config.dwh.driver != "none":
        with DwhSession.open(config.dwh) as dwh:
            dwh.connectivity_check()

    datasource = admin_common.create_datasource_impl(
        session, org, body.name, config, enable_field_summaries=body.enable_field_summaries
    )
    session.commit()

    return CreateDatasourceResponse(id=datasource.id)


@router.patch("/datasources/{datasource_id}", status_code=status.HTTP_204_NO_CONTENT)
def update_datasource(
    datasource: Annotated[tables.Datasource, Depends(adeps.datasource)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(require_user_from_token)],
    body: UpdateDatasourceRequest,
):
    if body.dsn is not None and body.dsn.type == "google_sheets":
        adeps.raise_unless_privileged(user)
    if body.name is not None:
        datasource.name = body.name
    if body.enable_field_summaries is not None:
        datasource.enable_field_summaries = body.enable_field_summaries
    if body.dsn is not None:
        raise_unless_safe_hostname(body.dsn)
        cfg = datasource.get_config()
        new_dwh = api_dsn_to_settings_dwh(body.dsn, cfg.dwh)
        # An experiment tab for Gsheets is identified by two things: the spreadsheet (this datasource's URL) and the
        # tab ID (Experiment.datasource_table). So once experiments exist, the datasource can't switch to a
        # different spreadsheet; switching tabs within the same spreadsheet is fine.
        if (
            isinstance(cfg.dwh, GoogleSheetsDsn)
            and isinstance(new_dwh, GoogleSheetsDsn)
            and cfg.dwh.get_spreadsheet_id() != new_dwh.get_spreadsheet_id()
            and session.scalar(select(tables.Experiment.id).where(tables.Experiment.datasource_id == datasource.id))
        ):
            raise LateValidationError(
                "Experiments read their outcomes from this datasource's spreadsheet. "
                "Create a new datasource to connect a different spreadsheet."
            )
        cfg.dwh = new_dwh
        datasource.set_config(cfg)

    datasource.clear_table_list()
    invalidate_inspect_tables = delete(tables.DatasourceTablesInspected).where(
        tables.DatasourceTablesInspected.datasource_id == datasource.id
    )
    session.execute(invalidate_inspect_tables)
    invalidate_inspect_field_cache(session, datasource.id)

    session.commit()
    return GENERIC_SUCCESS


@router.get("/datasources/{datasource_id}")
def get_datasource(
    datasource: Annotated[tables.Datasource, Depends(adeps.datasource_with_organization)],
) -> GetDatasourceResponse:
    """Returns detailed information about a specific datasource."""
    config = datasource.get_config()
    return GetDatasourceResponse(
        id=datasource.id,
        name=datasource.name,
        dsn=admin_api_converters.settings_dwh_to_api_dsn(config.dwh),
        organization_id=datasource.organization_id,
        organization_name=datasource.organization.name,
        enable_field_summaries=datasource.enable_field_summaries,
    )


@router.get(
    "/datasources/{datasource_id}/inspect",
    responses=DWH_ERROR_RESPONSES,
)
def inspect_datasource(
    datasource: Annotated[tables.Datasource, Depends(adeps.datasource)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    refresh: Annotated[bool, Query(description="Refresh the cache.")] = False,
) -> InspectDatasourceResponse:
    """Verifies connectivity to a datasource and returns a list of readable tables."""
    if datasource.get_config().dwh.driver == "none":
        return InspectDatasourceResponse(tables=[])

    if not refresh and cache_is_fresh(datasource.table_list_updated) and datasource.table_list is not None:
        return InspectDatasourceResponse(tables=datasource.table_list)

    with clear_db_table_cache_on_error(session, datasource):
        config = datasource.get_config()
        with DwhSession.open(config.dwh) as dwh:
            tablenames = dwh.list_tables()
        datasource.set_table_list(tablenames)
        session.commit()
        return InspectDatasourceResponse(tables=tablenames)


def invalidate_inspect_table_cache(session: Session, datasource_id: str) -> None:
    """Invalidates all table inspection cache entries for a datasource."""
    session.execute(
        delete(tables.DatasourceTablesInspected).where(tables.DatasourceTablesInspected.datasource_id == datasource_id)
    )


@router.get(
    "/datasources/{datasource_id}/inspect/{table_name}",
    responses=DWH_ERROR_RESPONSES,
)
def inspect_table_in_datasource(
    datasource: Annotated[tables.Datasource, Depends(adeps.datasource)],
    table_name: str,
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    refresh: Annotated[bool, Query(description="Refresh the cache.")] = False,
) -> InspectDatasourceTableResponse:
    """Inspects a single table in a datasource and returns a summary of its fields."""
    datasource_id = datasource.id
    if (
        not refresh
        and (cached := session.get(tables.DatasourceTablesInspected, (datasource_id, table_name)))
        and cache_is_fresh(cached.response_last_updated)
        and cached.response is not None
    ):
        return InspectDatasourceTableResponse.model_validate(cached.response)

    config = datasource.get_config()

    if config.dwh.driver == "none":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only remote datasources may be inspected.",
        )

    invalidate_inspect_table_cache(session, datasource_id)
    session.commit()

    with DwhSession.open(config.dwh) as dwh:
        # CannotFindTableError and DwhPermissionDeniedError will be handled by exceptionhandlers.py, before anything
        # is cached.
        table = dwh.inspect_table(table_name)
    response = create_inspect_table_response_from_table(table)

    invalidate_changed_field_summaries(session, datasource_id, table_name, response.fields)
    session.add(
        tables.DatasourceTablesInspected(
            datasource_id=datasource_id,
            table_name=table_name,
            response=response.model_dump(),
            response_last_updated=datetime.now(UTC),
        )
    )
    session.commit()

    return response


def invalidate_inspect_field_cache(session: Session, datasource_id: str) -> None:
    """Invalidates all field inspection cache entries for a datasource."""
    session.execute(
        delete(tables.DatasourceFieldsInspected).where(tables.DatasourceFieldsInspected.datasource_id == datasource_id)
    )


def field_summary_aad(datasource_id: str, table_name: str, field_name: str) -> str:
    """Returns the encryption context that binds a stored summary to its field.

    JSON keeps the encoding unambiguous: table and field names are arbitrary, so joining them with a delimiter could
    give two fields the same context.
    """
    return json.dumps(["field_summary", datasource_id, table_name, field_name], separators=(",", ":"))


def get_cached_field_summary(
    session: Session, datasource_id: str, table_name: str, field_name: str, *, refresh: bool
) -> InspectFieldResponse | None:
    """Returns the stored summary of a field, or None if it is missing, expired, unreadable, or has another cutoff.

    When refresh is true, a summary expires after INSPECT_FIELD_MIN_REFRESH_SECS at the latest.
    """
    # populate_existing because another request may have replaced a row that this session has already read.
    cached = session.get(
        tables.DatasourceFieldsInspected, (datasource_id, table_name, field_name), populate_existing=True
    )
    if cached is None or cached.max_distinct != flags.INSPECT_FIELD_MAX_DISTINCT:
        return None
    try:
        response_json = secretservice.get_symmetric().decrypt(
            cached.encrypted_response, field_summary_aad(datasource_id, table_name, field_name)
        )
    except Exception as exc:
        # Each encryption backend raises its own errors, such as for a retired key or an unreachable KMS. The summary
        # can be recomputed, so none of them should fail the request.
        logger.warning(f"Recomputing a field summary that could not be decrypted: {exc!r}")
        return None
    try:
        response = InspectFieldResponse.model_validate_json(response_json)
    except ValidationError:
        # Stored by a release whose response schema differed.
        return None
    timed_out = isinstance(response.summary, NoSummary) and response.summary.reason == NoSummaryReason.TIMEOUT
    ttl = flags.INSPECT_FIELD_TIMEOUT_CACHE_TTL_SECS if timed_out else flags.INSPECT_FIELD_CACHE_TTL_SECS
    if refresh:
        ttl = min(ttl, flags.INSPECT_FIELD_MIN_REFRESH_SECS)
    return response if cache_is_fresh(cached.response_last_updated, timedelta(seconds=ttl)) else None


def store_field_summary(
    session: Session,
    datasource_id: str,
    table_name: str,
    field_name: str,
    *,
    response: InspectFieldResponse,
    data_type: DataType | None,
    max_distinct: int,
) -> None:
    """Encrypts and stores the summary of a field, replacing any earlier one. Does not commit."""
    try:
        encrypted_response = secretservice.get_symmetric().encrypt(
            response.model_dump_json(), field_summary_aad(datasource_id, table_name, field_name)
        )
    except Exception as exc:
        # The caller already has the summary, so failing to cache it should not fail the request.
        logger.warning(f"Not storing a field summary that could not be encrypted: {exc!r}")
        return
    values = {
        "encrypted_response": encrypted_response,
        "data_type": data_type,
        "response_last_updated": datetime.now(UTC),
        "max_distinct": max_distinct,
    }
    session.execute(
        pg_insert(tables.DatasourceFieldsInspected)
        .values(datasource_id=datasource_id, table_name=table_name, field_name=field_name, **values)
        .on_conflict_do_update(index_elements=["datasource_id", "table_name", "field_name"], set_=values)
    )


def invalidate_changed_field_summaries(
    session: Session, datasource_id: str, table_name: str, fields: Iterable[FieldMetadata]
) -> None:
    """Deletes the stored field summaries of a table whose field is gone or has a different or unknown data type."""
    data_types = {field.field_name: field.data_type for field in fields}
    rows = session.scalars(
        select(tables.DatasourceFieldsInspected).where(
            tables.DatasourceFieldsInspected.datasource_id == datasource_id,
            tables.DatasourceFieldsInspected.table_name == table_name,
        )
    )
    for row in rows:
        if row.data_type is None or data_types.get(row.field_name) != row.data_type:
            session.delete(row)


@router.get(
    # Field names may contain slashes, which only a path parameter matches, even when they are percent-encoded.
    "/datasources/{datasource_id}/inspect/{table_name}/fields/{field_name:path}",
    responses=DWH_ERROR_RESPONSES,
)
def inspect_field_in_datasource(
    datasource: Annotated[tables.Datasource, Depends(adeps.datasource)],
    table_name: str,
    field_name: str,
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    refresh: Annotated[
        bool,
        Query(
            description="Recompute the summary instead of returning the stored one, unless it was just computed (by "
            "default, less than a minute ago)."
        ),
    ] = False,
) -> InspectFieldResponse:
    """Summarizes the values of one field in a table, as hints for building filters.

    The summary depends on the field's data type:
    - String fields: the most frequent non-null values, unless the field has too many distinct values.
    - Numeric, date, and timestamp fields: the smallest and largest values.
    - Boolean fields: the number of true, false, and null values.
    - Other fields: no summary.

    Summaries, including string values, are stored encrypted and reused until they expire or the data source is updated.
    A summary that takes too long to compute returns reason `timeout`, which is reused for a few minutes, unless an
    earlier summary has not expired: then that one is returned. On BigQuery, a summary that would scan too much data
    returns reason `too_large`.

    When the data source has not enabled field summaries, returns reason `disabled` without querying it.
    """
    if not datasource.enable_field_summaries:
        return InspectFieldResponse(summary=NoSummary(reason=NoSummaryReason.DISABLED))

    datasource_id = datasource.id
    if cached := get_cached_field_summary(session, datasource_id, table_name, field_name, refresh=refresh):
        return cached

    config = datasource.get_config()
    if config.dwh.driver == "none":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only remote datasources may be inspected.",
        )

    stored_config = datasource.config
    # End the transaction so that its connection returns to the pool during the warehouse work.
    session.commit()

    data_type: DataType | None
    summary: FieldSummary
    with DwhSession.open(config.dwh, timeout=flags.INSPECT_FIELD_TIMEOUT_SECS) as dwh:
        # Outside the try, so that a timeout while connecting propagates as a DwhTimeoutError (424).
        dwh.connect()
        try:
            data_type, summary = dwh.summarize_field(
                table_name,
                field_name,
                max_exemplars=flags.INSPECT_FIELD_MAX_EXEMPLARS,
                max_distinct=flags.INSPECT_FIELD_MAX_DISTINCT,
                max_bytes_billed=flags.INSPECT_FIELD_MAX_BYTES_BILLED,
            )
        except DwhTimeoutError:
            data_type, summary = None, NoSummary(reason=NoSummaryReason.TIMEOUT)
        except DwhBytesBilledLimitError:
            data_type, summary = None, NoSummary(reason=NoSummaryReason.TOO_LARGE)
    response = InspectFieldResponse(summary=summary)

    # The datasource may have been changed or deleted during the warehouse work, which deleted its stored summaries.
    # Storing this one would bring back values from the old connection, or values it no longer allows us to store. The
    # lock makes a concurrent change wait until this summary is committed, so that the change deletes it too.
    current = session.get(tables.Datasource, datasource_id, populate_existing=True, with_for_update={"read": True})
    if current is None or not current.enable_field_summaries or current.config != stored_config:
        session.rollback()
        return response

    # A timeout says nothing about the field, so it does not replace a summary that has not expired.
    if (
        isinstance(summary, NoSummary)
        and summary.reason == NoSummaryReason.TIMEOUT
        and (earlier := get_cached_field_summary(session, datasource_id, table_name, field_name, refresh=False))
    ):
        session.rollback()
        return earlier

    store_field_summary(
        session,
        datasource_id,
        table_name,
        field_name,
        response=response,
        data_type=data_type,
        max_distinct=flags.INSPECT_FIELD_MAX_DISTINCT,
    )
    session.commit()

    return response


@router.delete(
    "/organizations/{organization_id}/datasources/{datasource_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_datasource(
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(require_user_from_token)],
    organization_id: Annotated[str, Path(...)],
    datasource_id: Annotated[str, Path(...)],
    allow_missing: Annotated[
        bool,
        Query(description="When true, return a 204 even if the resource does not exist."),
    ] = False,
):
    """Deletes a datasource.

    The user must be a member of the organization that owns the datasource.
    """
    resource_query = select(tables.Datasource).where(
        tables.Datasource.organization_id == organization_id,
        tables.Datasource.id == datasource_id,
    )

    response = handle_delete(
        session,
        allow_missing,
        authz.is_user_authorized_on_organization(user, organization_id),
        resource_query,
    )
    session.commit()
    return response


@router.get("/datasources/{datasource_id}/apikeys")
def list_api_keys(
    datasource: Annotated[tables.Datasource, Depends(adeps.datasource_with_api_keys)],
) -> ListApiKeysResponse:
    """Returns API keys that have access to the datasource."""
    return ListApiKeysResponse(
        items=[
            ApiKeySummary(
                id=api_key.id,
                datasource_id=api_key.datasource_id,
                organization_id=datasource.organization_id,
                organization_name=datasource.organization.name,
            )
            for api_key in sorted(datasource.api_keys, key=lambda a: a.id)
        ]
    )


@router.post("/datasources/{datasource_id}/apikeys")
def create_api_key(
    datasource: Annotated[tables.Datasource, Depends(adeps.datasource)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
) -> CreateApiKeyResponse:
    """Creates an API key for the specified datasource.

    The user must belong to the organization that owns the requested datasource.
    """
    label, key = make_key()
    key_hash = hash_key_or_raise(key)
    api_key = tables.ApiKey(id=label, key=key_hash, datasource_id=datasource.id)
    session.add(api_key)
    session.commit()
    return CreateApiKeyResponse(id=label, datasource_id=datasource.id, key=key)


@router.delete(
    "/datasources/{datasource_id}/apikeys/{api_key_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_api_key(
    datasource_id: str,
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(require_user_from_token)],
    api_key_id: Annotated[str, Path(...)],
    allow_missing: Annotated[
        bool,
        Query(description="When true, return a 204 even if the resource does not exist."),
    ] = False,
):
    """Deletes the specified API key."""
    resource_query = (
        select(tables.ApiKey)
        .join(tables.Datasource)
        .where(tables.Datasource.id == datasource_id, tables.ApiKey.id == api_key_id)
    )
    response = handle_delete(
        session,
        allow_missing,
        authz.is_user_authorized_on_datasource(user, datasource_id),
        resource_query,
    )
    session.commit()
    return response


@router.post("/datasources/{datasource_id}/experiments", responses=DWH_ERROR_RESPONSES)
def create_experiment(
    datasource: Annotated[tables.Datasource, Depends(adeps.datasource)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    body: CreateExperimentRequest,
    stratify_on_metrics: Annotated[
        bool,
        Query(description="When true, also stratify on metrics during assignment."),
    ] = True,
    random_state: Annotated[
        int | None,
        Query(
            description="Specify a random seed for reproducibility.",
            include_in_schema=False,
        ),
    ] = None,
) -> CreateExperimentResponse:
    """Creates a new experiment in the specified datasource."""
    if body.design_spec.ids_are_present():
        raise LateValidationError("Invalid DesignSpec: UUIDs must not be set.")

    # Validate webhook IDs exist and belong to organization
    organization_id = datasource.organization_id
    validated_webhooks = validate_webhooks(
        session=session, organization_id=organization_id, request_webhooks=body.webhooks
    )

    response = experiments_common.create_experiment_impl(
        request=body,
        datasource=datasource,
        xngin_session=session,
        stratify_on_metrics=stratify_on_metrics,
        random_state=random_state,
        validated_webhooks=validated_webhooks,
    )
    session.commit()
    return response


@router.get(
    "/datasources/{datasource_id}/experiments/{experiment_id}/analyze",
    description="""
    For preassigned experiments, and online experiments (except contextual bandits),
    returns an analysis of the experiment's performance, given datasource and experiment ID.""",
    responses=DWH_ERROR_RESPONSES,
)
def analyze_experiment(
    experiment: Annotated[tables.Experiment, Depends(adeps.experiment_for_analysis)],
    datasource: Annotated[tables.Datasource, Depends(adeps.datasource)],
    xngin_session: Annotated[Session, Depends(xngin_sync_db_session)],
    baseline_arm_id: Annotated[
        str | None,
        Query(
            description="UUID of the baseline arm. If None, the first design spec arm is used.",
        ),
    ] = None,
) -> ExperimentAnalysisResponse:
    design_spec = ExperimentStorageConverter(experiment).get_design_spec()
    match design_spec:
        case PreassignedFrequentistExperimentSpec() | OnlineFrequentistExperimentSpec():
            # Always assume the first arm is the baseline; UI can override this.
            baseline_arm_id = baseline_arm_id or design_spec.arms[0].arm_id
            assert baseline_arm_id is not None
            return experiments_common.analyze_experiment_freq_impl(
                xngin_session, datasource.get_config(), experiment, baseline_arm_id, design_spec.metrics
            )
        case MABExperimentSpec() | MABDwhExperimentSpec():
            return experiments_common.analyze_experiment_bandit_impl(xngin_session, experiment)
        case CMABExperimentSpec():
            raise LateValidationError(
                """Invalid experiment type for bandit analysis; for CMAB experiments,
                use the corresponding POST endpoint.""",
            )
        case _:
            assert_never(design_spec)


@router.post(
    "/datasources/{datasource_id}/experiments/{experiment_id}/analyze_cmab",
    description="""
    For contextual bandit experiments, returns an analysis of the experiment's performance,
    given datasource and experiment ID and context values as input.""",
)
def analyze_cmab_experiment(
    experiment: Annotated[tables.Experiment, Depends(adeps.experiment_with_contexts)],
    xngin_session: Annotated[Session, Depends(xngin_sync_db_session)],
    body: CMABContextInputRequest,
) -> ExperimentAnalysisResponse:
    if experiment.experiment_type != ExperimentsType.CMAB_ONLINE.value:
        raise LateValidationError(
            f"Experiment {experiment.id} is a {experiment.experiment_type} experiment, and not a "
            f"{ExperimentsType.CMAB_ONLINE.value} experiment. Please use the corresponding GET endpoint to "
            f"retrieve an experiment analysis."
        )

    if body.context_inputs is None:
        raise LateValidationError("context_inputs must be provided when analyzing a CMAB experiment.")
    sorted_context_inputs = sort_contexts_by_id_or_raise(experiment.contexts, body.context_inputs)

    return experiments_common.analyze_experiment_bandit_impl(
        xngin_session, experiment, context_vals=[ci.context_value for ci in sorted_context_inputs]
    )


EXPERIMENT_STATE_TRANSITION_RESPONSES: dict[int | str, dict[str, Any]] = {
    204: {"model": None, "description": "Experiment state updated successfully."},
    409: {
        "model": HTTPExceptionError,
        "description": "Experiment is not in a valid state to transition to the target state.",
    },
}


@router.post(
    "/datasources/{datasource_id}/experiments/{experiment_id}/commit",
    responses={**EXPERIMENT_STATE_TRANSITION_RESPONSES, **DWH_ERROR_RESPONSES},
    status_code=status.HTTP_204_NO_CONTENT,
)
def commit_experiment(
    experiment: Annotated[tables.Experiment, Depends(adeps.experiment_for_commit)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
):
    result = experiments_common.commit_experiment_impl(session, experiment)
    if result == experiments_common.CommitExperimentResult.INVALID_STATE:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Invalid state: {experiment.state}")
    session.commit()
    return GENERIC_SUCCESS


@router.post(
    "/datasources/{datasource_id}/experiments/{experiment_id}/abandon",
    responses=EXPERIMENT_STATE_TRANSITION_RESPONSES,
    status_code=status.HTTP_204_NO_CONTENT,
)
def abandon_experiment(
    experiment: Annotated[tables.Experiment, Depends(adeps.experiment)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
):
    result = experiments_common.abandon_experiment_impl(experiment)
    if result == AbandonExperimentResult.INVALID_STATE:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Invalid state: {experiment.state}")
    session.commit()
    return GENERIC_SUCCESS


@router.get("/organizations/{organization_id}/experiments")
def list_organization_experiments(
    organization: Annotated[tables.Organization, Depends(adeps.organization)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
) -> ListExperimentsResponse:
    """Returns a list of experiments in the organization."""
    return experiments_common.list_organization_or_datasource_experiments_impl(
        xngin_session=session, organization_id=organization.id
    )


@router.get("/datasources/{datasource_id}/experiments/{experiment_id}")
def get_experiment_for_ui(
    experiment: Annotated[tables.Experiment, Depends(adeps.experiment_for_ui)],
) -> GetExperimentForUiResponse:
    """Returns the experiment with the specified ID."""
    return GetExperimentForUiResponse(
        config=experiments_common.get_experiment_impl(experiment),
        experiment_schema=make_schema_from_experiment(experiment),
    )


@router.get(
    "/datasources/{datasource_id}/experiments/{experiment_id}/assignments/csv",
    summary=(
        "Export experiment assignments as CSV file; BalanceCheck not included. "
        "csv header form: participant_id,[cluster_key,]arm_id,arm_name,created_at,strata_name1,strata_name2,... "
        "Strata that clash with an earlier column are prefixed with strata_."
    ),
    response_class=CsvStreamingResponse,
)
def get_experiment_assignments_as_csv_for_ui(
    experiment: Annotated[tables.Experiment, Depends(adeps.experiment_for_csv_export)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
) -> CsvStreamingResponse:
    # TODO: update for bandits
    return experiments_common_csv.get_experiment_assignments_as_csv_impl(session, experiment)


@router.patch("/datasources/{datasource_id}/experiments/{experiment_id}", status_code=status.HTTP_204_NO_CONTENT)
def update_experiment(
    experiment: Annotated[tables.Experiment, Depends(adeps.experiment)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    body: UpdateExperimentRequest,
):
    if experiment.state != ExperimentState.COMMITTED:
        raise LateValidationError("Experiment must have been committed to be updated.")

    if body.name is not None:
        experiment.name = body.name
    if body.description is not None:
        experiment.description = body.description
    if body.design_url is not None:
        experiment.design_url = body.design_url
    if body.start_date is not None:
        end_date = body.end_date or experiment.end_date
        if end_date <= body.start_date:
            raise LateValidationError("New start date must be before end date.")
        experiment.start_date = body.start_date
    if body.end_date is not None and body.end_date != experiment.end_date:
        if body.end_date <= experiment.start_date:
            raise LateValidationError("New end date must be after start date.")
        if body.end_date < datetime.now(UTC) + MIN_TIME_UNTIL_NEW_END_DATE:
            minimum_notice = precisedelta(MIN_TIME_UNTIL_NEW_END_DATE, minimum_unit="minutes")
            raise LateValidationError(f"New end date must be at least {minimum_notice} from now.")
        experiment.end_date = body.end_date
        session.execute(
            update(tables.Experiment)
            .where(
                tables.Experiment.id == experiment.id,
                tables.Experiment.stopped_assignments_reason == StopAssignmentReason.END_DATE,
            )
            .values(stopped_assignments_at=None, stopped_assignments_reason=None)
            .execution_options(synchronize_session="fetch")
        )
    if body.decision is not None:
        experiment.decision = body.decision
    if body.impact is not None:
        experiment.impact = body.impact

    session.commit()
    return GENERIC_SUCCESS


@router.delete(
    "/datasources/{datasource_id}/experiments/{experiment_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_experiment(
    datasource_id: str,
    experiment_id: str,
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    user: Annotated[tables.User, Depends(require_user_from_token)],
    allow_missing: Annotated[
        bool,
        Query(description="When true, return a 204 even if the resource does not exist."),
    ] = False,
):
    """Deletes the experiment with the specified ID."""
    resource_query = select(tables.Experiment).where(
        tables.Experiment.datasource_id == datasource_id,
        tables.Experiment.id == experiment_id,
    )
    response = handle_delete(
        session, allow_missing, authz.is_user_authorized_on_datasource(user, datasource_id), resource_query
    )
    session.commit()
    return response


@router.delete(
    "/datasources/{datasource_id}/experiments/{experiment_id}/data",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_experiment_data(
    experiment: Annotated[tables.Experiment, Depends(adeps.experiment)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    body: DeleteExperimentDataRequest,
):
    """Deletes specific data associated with an experiment."""
    if body.assignments:
        etype = ExperimentsType(experiment.experiment_type)
        if etype.is_freq():
            session.execute(delete(tables.ArmAssignment).where(tables.ArmAssignment.experiment_id == experiment.id))
        else:
            session.execute(delete(tables.Draw).where(tables.Draw.experiment_id == experiment.id))
        session.execute(
            delete(tables.ArmStats).where(
                tables.ArmStats.arm_id.in_(select(tables.Arm.id).where(tables.Arm.experiment_id == experiment.id))
            )
        )

    if body.snapshots:
        session.execute(delete(tables.Snapshot).where(tables.Snapshot.experiment_id == experiment.id))

    session.commit()
    return GENERIC_SUCCESS


@router.patch(
    "/datasources/{datasource_id}/experiments/{experiment_id}/arms/{arm_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def update_arm(
    experiment: Annotated[tables.Experiment, Depends(adeps.experiment)],
    arm_id: str,
    body: UpdateArmRequest,
    session: Annotated[Session, Depends(xngin_sync_db_session)],
):
    if experiment.state != ExperimentState.COMMITTED:
        raise LateValidationError("Experiment must have been committed to update arms.")

    arm = next((arm for arm in experiment.arms if arm.id == arm_id), None)
    if arm is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Arm not found.")

    if body.name is not None:
        arm.name = body.name
    if body.description is not None:
        arm.description = body.description

    session.commit()
    return GENERIC_SUCCESS


@router.post(
    "/datasources/{datasource_id}/experiments/{experiment_id}/arms/update",
    status_code=status.HTTP_204_NO_CONTENT,
)
def update_bandit_arms_for_ui(
    experiment: Annotated[tables.Experiment, Depends(adeps.experiment)],
    session: Annotated[Session, Depends(xngin_sync_db_session)],
    update_from_initial_prior: Annotated[
        bool,
        Query(
            description=(
                "Rebuild every arm from its initial prior using all recorded outcomes, instead of applying only "
                "the outcomes recorded since the last update."
            )
        ),
    ] = False,
):
    """Updates a bandit experiment's arms from recorded outcomes, as the experiments API's arm update does.

    The admin UI can't call the experiments API, which authenticates with a datasource API key, so this exposes the
    same update to signed-in members of the experiment's organization.
    """
    if not ExperimentsType(experiment.experiment_type).is_bandit():
        raise LateValidationError("Only bandit experiments have arms to update.")

    experiments_common.update_bandit_arms_impl(session, experiment, update_from_initial_prior=update_from_initial_prior)
    session.commit()
    return GENERIC_SUCCESS


@router.post(
    "/datasources/{datasource_id}/power",
    responses=DWH_ERROR_RESPONSES,
)
def power_check(
    datasource: Annotated[tables.Datasource, Depends(adeps.datasource)],
    body: PowerRequest,
) -> PowerResponse:
    """Performs a power check for the specified datasource.

    Metrics carrying baseline stats (e.g. echoed back from a prior power check response) are used
    as-is rather than re-queried from the data warehouse. When no metric needs the warehouse — every
    metric has baseline stats, and cluster stats for cluster-randomized designs — the warehouse is
    not contacted at all, so the request is not validated against the participants table.
    """
    dsconfig = datasource.get_config()
    if isinstance(dsconfig.dwh, NoDwh):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Power checks are not supported for datasources without a data warehouse.",
        )

    filters = body.filters
    cluster_key = body.cluster_key
    # Exclude rows without a valid cluster key.
    if cluster_key is not None:
        filters = [*filters, Filter(field_name=cluster_key, relation=Relation.EXCLUDES, value=[None])]

    metrics_missing_stats = [m for m in body.metrics if not m.has_baseline_stats]
    needs_cluster_stats = cluster_key is not None and any(
        not m.has_cluster_stats or m.available_n_clusters is None for m in body.metrics
    )

    if not metrics_missing_stats and not needs_cluster_stats:
        # Every metric arrived with baseline stats (and cluster stats where needed), so the
        # warehouse is not contacted at all.
        metric_stats = [m.to_design_spec_metric() for m in body.metrics]
    else:
        # Only queries run inside the session; stats are computed from the raw rows after the
        # connection is closed. Metrics carrying baseline stats are not queried.
        raw_metric_stats = raw_cluster_stats = None
        fields_needing_cluster_stats = []
        with DwhSession.open(dsconfig.dwh) as dwh:
            sa_table = dwh.inspect_table(body.table_name, check_readable=False)
            # Validate the fields used in the request are present in the table and that filter values are valid.
            _ = validate_power_fields_or_raise(
                sa_table,
                metrics=body.metrics,
                filters=body.filters,
                cluster_key=body.cluster_key,
            )

            if metrics_missing_stats:
                raw_metric_stats = dwh.get_raw_metric_stats(sa_table, metrics=metrics_missing_stats, filters=filters)

            # We get the available_n_clusters from this sufficient-statistics query, so run it even
            # when the user supplied stats but not the cluster count.
            if cluster_key is not None and needs_cluster_stats:
                fields_needing_cluster_stats = [m.field_name for m in body.metrics if not m.has_cluster_stats]
                # Shifting each metric by its mean keeps the sums of squares in the
                # sufficient-statistics query numerically stable. The mean comes from the raw
                # query row for queried metrics and from the supplied baseline for echoed ones.
                supplied_baselines = {m.field_name: m.metric_baseline for m in body.metrics if m.has_baseline_stats}
                queried_aliases = FieldAliases(m.field_name for m in metrics_missing_stats)
                outcome_shifts = {}
                for field_name in fields_needing_cluster_stats:
                    if field_name in supplied_baselines:
                        mean = supplied_baselines[field_name]
                    else:
                        mean = (
                            raw_metric_stats[f"{queried_aliases.alias(field_name)}__mean"]
                            if raw_metric_stats is not None
                            else None
                        )
                    if mean is not None:
                        outcome_shifts[field_name] = mean
                raw_cluster_stats = dwh.get_cluster_sufficient_stats(
                    sa_table,
                    cluster_column_name=cluster_key,
                    outcome_column_names=fields_needing_cluster_stats,
                    filters=filters,
                    outcome_shifts=outcome_shifts,
                )

        db_metric_stats = (
            build_metric_stats(raw_metric_stats, sa_table, metrics_missing_stats)
            if raw_metric_stats is not None
            else []
        )
        db_metric_stats_by_name = {m.field_name: m for m in db_metric_stats}
        metric_stats = [
            m.to_design_spec_metric() if m.has_baseline_stats else db_metric_stats_by_name[m.field_name]
            for m in body.metrics
        ]

        # Augment with cluster-level stats if this is a cluster-randomized design.
        if cluster_key is not None:
            db_cluster_stats = (
                calculate_cluster_stats(raw_cluster_stats, cluster_key, fields_needing_cluster_stats)
                if raw_cluster_stats is not None
                else {}
            )
            request_metrics_by_name = {m.field_name: m for m in body.metrics}
            for metric_stat in metric_stats:
                req_metric = request_metrics_by_name[metric_stat.field_name]
                # Always use the cluster count from the query if available, as the user can't
                # manually set it, only echo back a value we sent to the FE.
                if raw_cluster_stats is not None:
                    metric_stat.available_n_clusters = len(raw_cluster_stats)
                else:
                    metric_stat.available_n_clusters = req_metric.available_n_clusters
                # If the user provided ICC, avg_cluster_size, and cv, use them instead of deriving from the dwh.
                if req_metric.has_cluster_stats:
                    metric_stat.icc = req_metric.icc
                    metric_stat.avg_cluster_size = req_metric.avg_cluster_size
                    metric_stat.cv = req_metric.cv
                else:
                    cluster_stats = db_cluster_stats[metric_stat.field_name]
                    metric_stat.icc = cluster_stats["icc"]
                    metric_stat.avg_cluster_size = cluster_stats["avg_cluster_size"]
                    metric_stat.cv = cluster_stats["cv"]

    return PowerResponse(
        analyses=check_power(
            metrics=metric_stats,
            n_arms=body.n_arms,
            power=body.power,
            alpha=body.alpha,
            arm_weights=body.arm_weights,
            desired_n=body.desired_n,
            desired_n_clusters=body.desired_n_clusters,
            desired_ns=body.desired_ns,
            desired_ns_clusters=body.desired_ns_clusters,
        )
    )


def raise_unless_safe_hostname(dsn: Dsn) -> None:
    """Raises a 400 if the DNS name in dsn is possibly attempting to connect to resources on local network."""
    if isinstance(dsn, PostgresDsn | RedshiftDsn):
        try:
            safe_resolve(dsn.host)
        except DnsLookupError as err:
            raise HTTPException(
                status_code=400,
                detail="DNS resolution failed. Check datasource hostname and try again.",
            ) from err
