import secrets

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from xngin.apiserver.limits import MAX_LENGTH_OF_NAME_VALUE
from xngin.apiserver.routers.admin.admin_api_types import AddWebhookToOrganizationRequest
from xngin.apiserver.settings import NoDwh, RemoteDatabaseConfig
from xngin.apiserver.sqla import tables

DEFAULT_NO_DWH_SOURCE_NAME = "API Only"

_DEFAULT_ORGANIZATION_NAME_SUFFIX = "'s Organization"


def default_organization_name(email: str) -> str:
    """Returns the name of an organization created on behalf of the user with this email address.

    The name is derived from the part of the address before the last "@" (or the whole string if there is no "@"),
    truncated so that the name fits within MAX_LENGTH_OF_NAME_VALUE.
    """
    local, sep, _ = email.rpartition("@")
    if not sep:
        local = email
    max_local_length = MAX_LENGTH_OF_NAME_VALUE - len(_DEFAULT_ORGANIZATION_NAME_SUFFIX)
    return f"{local[:max_local_length]}{_DEFAULT_ORGANIZATION_NAME_SUFFIX}"


def find_user_by_email(session: Session, email: str) -> tables.User | None:
    """Finds the user whose email address matches case-insensitively."""
    return session.scalars(select(tables.User).where(func.lower(tables.User.email) == func.lower(email))).one_or_none()


def find_or_create_user_by_email(session: Session, email: str) -> tables.User:
    """Returns the user whose email address matches case-insensitively, creating one with this address if none does.

    Tolerates a concurrent request creating the same user, even with an address that differs only in case.
    """
    if user := find_user_by_email(session, email):
        return user
    created_id = session.scalar(
        pg_insert(tables.User).values(email=email).on_conflict_do_nothing().returning(tables.User.id)
    )
    if created_id is None:
        return session.scalars(select(tables.User).where(func.lower(tables.User.email) == func.lower(email))).one()
    return session.get_one(tables.User, created_id)


def create_datasource_impl(
    session: Session,
    org: tables.Organization,
    name: str,
    config: RemoteDatabaseConfig,
    *,
    enable_field_summaries: bool | None = None,
) -> tables.Datasource:
    """Adds a datasource to the session. When enable_field_summaries is None, the column's default is used."""
    datasource = tables.Datasource(id=tables.datasource_id_factory(), name=name, organization=org).set_config(config)
    if enable_field_summaries is not None:
        datasource.enable_field_summaries = enable_field_summaries
    session.add(datasource)
    return datasource


def create_organization_impl(session: Session, user: tables.User, name: str) -> tables.Organization:
    organization = tables.Organization(name=name)
    session.add(organization)
    organization.users.append(user)  # Add the creating user to the organization

    nodwh_config = RemoteDatabaseConfig(type="remote", dwh=NoDwh())
    nodwh_datasource = tables.Datasource(name=DEFAULT_NO_DWH_SOURCE_NAME, organization=organization).set_config(
        nodwh_config
    )
    session.add(nodwh_datasource)
    return organization


def create_webhook_impl(
    session: Session, org_id: str, webhook: AddWebhookToOrganizationRequest
) -> tuple[str, tables.Webhook]:
    """Creates a webhook and returns its auth token and its entity."""
    auth_token = secrets.token_hex(16)
    entity = tables.Webhook(
        direction=webhook.direction,
        type=webhook.type,
        name=webhook.name,
        url=getattr(webhook, "url", None),
        auth_token=auth_token,
        organization_id=org_id,
    )
    session.add(entity)
    return auth_token, entity
