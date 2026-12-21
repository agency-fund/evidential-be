import base64
from typing import assert_never

from xngin.apiserver import settings
from xngin.apiserver.routers.admin import admin_api_types as aapi
from xngin.apiserver.sqla import tables

CREDENTIALS_UNAVAILABLE_MESSAGE = (
    "Credentials may only be omitted from datasource updates when the existing configuration uses the same "
    "type of credentials."
)
CREDENTIALS_DESTINATION_CHANGED_MESSAGE = (
    "The password must be entered again when the host, port, user or database of the datasource changes, or when "
    "its sslmode is weakened."
)

_SSLMODE_STRENGTH = {"disable": 0, "require": 1, "verify-ca": 2, "verify-full": 3}


class CredentialsUnavailableError(Exception):
    """Raised when a mutation to a datasource was requested but the datasource's previous credentials are not usable."""

    def __init__(self, message: str = CREDENTIALS_UNAVAILABLE_MESSAGE):
        super().__init__(message)


def _is_same_destination(new: settings.Dsn, current: settings.Dsn) -> bool:
    """Returns True if the password stored for current may be reused to connect to new.

    The driver is not compared: settings_dwh_to_api_dsn derives the API type from the hostname, so an unchanged
    datasource can come back with a different driver than the one stored.
    """
    return (
        new.host == current.host
        and new.port == current.port
        and new.user == current.user
        and new.dbname == current.dbname
        and _SSLMODE_STRENGTH[new.sslmode] >= _SSLMODE_STRENGTH[current.sslmode]
    )


def api_dsn_to_settings_dwh(dsn: aapi.Dsn, current: settings.Dwh | None = None) -> settings.Dwh:
    """Converts an Admin API DSN to a settings.Dwh.

    Hidden credentials in dsn are taken from current. Raises CredentialsUnavailableError if current has no
    credentials of that type, or if dsn would send a password to a different connection (see
    _is_same_destination). BigQuery service account credentials are reused regardless of the project.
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
            reused = current if isinstance(dsn.password, aapi.Hidden) and isinstance(current, settings.Dsn) else None
            if reused is not None:
                password = reused.password
            elif isinstance(dsn.password, aapi.RevealedStr):
                password = dsn.password.value
            else:
                raise CredentialsUnavailableError()
            if isinstance(dsn, aapi.PostgresDsn):
                new = settings.Dsn(
                    driver="postgresql+psycopg",
                    host=dsn.host,
                    port=dsn.port,
                    user=dsn.user,
                    password=password,
                    dbname=dsn.dbname,
                    sslmode=dsn.sslmode,
                    search_path=dsn.search_path,
                )
            else:
                new = settings.Dsn(
                    driver="postgresql+psycopg2",
                    host=dsn.host,
                    port=dsn.port,
                    user=dsn.user,
                    password=password,
                    dbname=dsn.dbname,
                    sslmode="verify-full",
                    search_path=dsn.search_path,
                )
            if reused is not None and not _is_same_destination(new, reused):
                raise CredentialsUnavailableError(CREDENTIALS_DESTINATION_CHANGED_MESSAGE)
            return new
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
