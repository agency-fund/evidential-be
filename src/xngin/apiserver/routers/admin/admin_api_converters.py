import base64
from typing import assert_never

from xngin.apiserver import settings
from xngin.apiserver.routers.admin import admin_api_types as aapi
from xngin.apiserver.sqla import tables

CREDENTIALS_UNAVAILABLE_MESSAGE = (
    "Credentials may only be omitted from datasource updates when the existing configuration uses the same "
    "type of credentials."
)


class CredentialsUnavailableError(Exception):
    """Raised when a mutation to a datasource was requested but the datasource's previous credentials are not usable."""

    def __init__(self, *args):
        super().__init__(CREDENTIALS_UNAVAILABLE_MESSAGE)


def api_dsn_to_settings_dwh(dsn: aapi.Dsn, current: settings.Dwh | None = None) -> settings.Dwh:
    """Converts an Admin API DSN to a settings.Dwh.

    The credentials from current, if available, and of a compatible type to dsn, will be used if dsn's credentials
    are hidden.
    """
    match dsn:
        case aapi.ApiOnlyDsn():
            return settings.NoDwh()
        case aapi.GoogleSheetsDsn():
            return settings.GoogleSheetsDsn(spreadsheet_url=dsn.spreadsheet_url)
        case aapi.BqDsn():
            if isinstance(dsn.credentials, aapi.Hidden) and isinstance(current, settings.BqDsn):
                credentials = current.credentials
            elif isinstance(dsn.credentials, aapi.GcpServiceAccount):
                credentials = settings.GcpServiceAccountInfo(
                    content_base64=base64.standard_b64encode(dsn.credentials.content.encode()).decode()
                )
            else:
                raise CredentialsUnavailableError()
            return settings.BqDsn(
                driver="bigquery",
                project_id=dsn.project_id,
                dataset_id=dsn.dataset_id,
                credentials=credentials,
            )
        case aapi.PostgresDsn() | aapi.RedshiftDsn():
            if isinstance(dsn.password, aapi.Hidden) and isinstance(current, settings.Dsn):
                password = current.password
            elif isinstance(dsn.password, aapi.RevealedStr):
                password = dsn.password.value
            else:
                raise CredentialsUnavailableError()
            if isinstance(dsn, aapi.PostgresDsn):
                return settings.Dsn(
                    driver="postgresql+psycopg",
                    host=dsn.host,
                    port=dsn.port,
                    user=dsn.user,
                    password=password,
                    dbname=dsn.dbname,
                    sslmode=dsn.sslmode,
                    search_path=dsn.search_path,
                )
            return settings.Dsn(
                driver="postgresql+psycopg2",
                host=dsn.host,
                port=dsn.port,
                user=dsn.user,
                password=password,
                dbname=dsn.dbname,
                sslmode="verify-full",
                search_path=dsn.search_path,
            )
        case _:
            raise TypeError(type(dsn))


def settings_dwh_to_api_dsn(dwh: settings.Dwh) -> aapi.Dsn:
    """Converts a settings.Dwh to an aapi.Dsn.

    Stored credentials are never converted; they are always replaced with aapi.Hidden.
    """
    match dwh:
        case settings.NoDwh():
            return aapi.ApiOnlyDsn()
        case settings.GoogleSheetsDsn():
            return aapi.GoogleSheetsDsn(spreadsheet_url=dwh.spreadsheet_url)
        case settings.BqDsn():
            return aapi.BqDsn(
                project_id=dwh.project_id,
                dataset_id=dwh.dataset_id,
                credentials=aapi.Hidden(),
            )
        case settings.Dsn():
            if dwh.is_redshift():
                return aapi.RedshiftDsn(
                    dbname=dwh.dbname,
                    host=dwh.host,
                    password=aapi.Hidden(),
                    port=dwh.port,
                    search_path=dwh.search_path,
                    user=dwh.user,
                )
            return aapi.PostgresDsn(
                dbname=dwh.dbname,
                host=dwh.host,
                password=aapi.Hidden(),
                port=dwh.port,
                search_path=dwh.search_path,
                sslmode=dwh.sslmode,
                user=dwh.user,
            )
        case _:
            raise TypeError(dwh)


def convert_snapshot_to_api_snapshot(snapshot: tables.Snapshot) -> aapi.Snapshot:
    status: aapi.SnapshotStatus
    match snapshot.status:
        case "success":
            status = aapi.SnapshotStatus.SUCCESS
        case "failed":
            status = aapi.SnapshotStatus.FAILED
        case _:
            assert_never(snapshot.status)

    return aapi.Snapshot(
        experiment_id=snapshot.experiment_id,
        id=snapshot.id,
        status=status,
        created_at=snapshot.created_at,
        updated_at=snapshot.updated_at,
        data=snapshot.data,
        details={"message": snapshot.message} if snapshot.message else None,
    )


def convert_api_snapshot_status_to_snapshot_status(status: aapi.SnapshotStatus) -> tables.SnapshotStatus:
    match status:
        case aapi.SnapshotStatus.SUCCESS:
            return "success"
        case aapi.SnapshotStatus.FAILED:
            return "failed"


def convert_feedback_to_summary(feedback: tables.Feedback) -> aapi.FeedbackSummary:
    """Converts feedback to the API type.

    Reads feedback.user and feedback.organization, so preload them when converting many rows.
    """
    author = feedback.user
    return aapi.FeedbackSummary(
        id=feedback.id,
        organization_id=feedback.organization_id,
        organization_name=feedback.organization.name,
        created_at=feedback.created_at,
        updated_at=feedback.updated_at,
        text=feedback.text,
        # Drop tags that are no longer FeedbackTag values, rather than failing to list the feedback.
        tags=[aapi.FeedbackTag(tag) for tag in feedback.tags if tag in aapi.FeedbackTag],
        resolved=feedback.resolved_at is not None,
        resolved_at=feedback.resolved_at,
        author_email=author.email if author is not None else None,
        author_deleted=feedback.user_id is None,
    )
