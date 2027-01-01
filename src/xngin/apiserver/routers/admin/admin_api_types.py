from datetime import datetime
from typing import Annotated, Literal
from urllib.parse import urlparse

from annotated_types import Ge, Le
from humanize import precisedelta
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat, field_validator

from xngin.apiserver.common_field_types import FieldName
from xngin.apiserver.dns.safe_resolve import DnsLookupError, safe_resolve
from xngin.apiserver.dwh.dwh_utils import parse_spreadsheet_url
from xngin.apiserver.dwh.inspection_types import ParticipantsSchema
from xngin.apiserver.limits import (
    MAX_LENGTH_OF_DESCRIPTION_VALUE,
    MAX_LENGTH_OF_DOMAIN_VALUE,
    MAX_LENGTH_OF_EMAIL_VALUE,
    MAX_LENGTH_OF_FEEDBACK_TEXT,
    MAX_LENGTH_OF_ID_VALUE,
    MAX_LENGTH_OF_NAME_VALUE,
    MAX_LENGTH_OF_URL_VALUE,
    MAX_NUMBER_OF_FEEDBACK_TAGS,
    MIN_TIME_UNTIL_NEW_END_DATE,
)
from xngin.apiserver.routers.auth.signup_policy import normalize_domain
from xngin.apiserver.routers.common_api_types import (
    ApiBaseModel,
    ConstrainedUrl,
    ExperimentAnalysisResponse,
    ExperimentConfig,
    GcpServiceAccountBlob,
    Impact,
    PaginatedResponse,
)
from xngin.apiserver.routers.common_enums import (
    DataType,
    FeedbackTag,
    NoSummaryReason,
    SignupMode,
    SnapshotStatus,
)


def validate_webhook_url(url: str) -> str:
    """Validates that a URL is a properly formatted HTTP or HTTPS URL."""
    parsed = urlparse(url)
    if not parsed.scheme or parsed.scheme not in {"http", "https"}:
        raise ValueError("URL must use http or https scheme")
    if not parsed.netloc:
        raise ValueError("URL must include a valid domain")
    try:
        safe_resolve(parsed.hostname)
    except DnsLookupError as e:
        raise ValueError(f"Failed to resolve hostname from webhook URL: {parsed.hostname}") from e
    return url


class AdminApiBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Snapshot(AdminApiBaseModel):
    experiment_id: Annotated[str, Field(description="The experiment that this snapshot was captured for.")]
    id: Annotated[str, Field(description="The unique ID of the snapshot.")]

    status: Annotated[
        SnapshotStatus,
        Field(description="The status of the snapshot. When not `success`, data will be null."),
    ]
    details: Annotated[dict | None, Field(description="Additional data about this snapshot.")]
    created_at: Annotated[datetime, Field(description="The time the snapshot was requested.")]
    updated_at: Annotated[datetime, Field(description="The time the snapshot was acquired.")]
    data: Annotated[ExperimentAnalysisResponse | None, Field(description="Analysis results as of the updated_at time.")]


class GetSnapshotResponse(AdminApiBaseModel):
    """Describes the status and content of a snapshot."""

    snapshot: Annotated[Snapshot, Field(description="The snapshot.")]


class ListSnapshotsResponse(PaginatedResponse, AdminApiBaseModel):
    items: list[Snapshot]
    latest_failure: Annotated[
        datetime | None,
        Field(
            description="The timestamp of the latest snapshot that failed, or "
            "null if there have been no snapshot failures."
        ),
    ]


class CreateOrganizationRequest(AdminApiBaseModel):
    name: Annotated[str, Field(max_length=MAX_LENGTH_OF_NAME_VALUE)]


class CreateOrganizationResponse(AdminApiBaseModel):
    id: Annotated[str, Field(max_length=MAX_LENGTH_OF_ID_VALUE)]


class UpdateOrganizationRequest(AdminApiBaseModel):
    name: Annotated[str | None, Field(max_length=MAX_LENGTH_OF_NAME_VALUE)] = None


class OrganizationSummary(AdminApiBaseModel):
    id: Annotated[str, Field(max_length=MAX_LENGTH_OF_ID_VALUE)]
    name: Annotated[str, Field(max_length=MAX_LENGTH_OF_NAME_VALUE)]


class DatasourceSummary(AdminApiBaseModel):
    id: Annotated[str, Field(max_length=MAX_LENGTH_OF_ID_VALUE)]
    name: Annotated[str, Field(max_length=MAX_LENGTH_OF_NAME_VALUE)]
    driver: str
    type: str
    organization_id: Annotated[str, Field(max_length=MAX_LENGTH_OF_ID_VALUE)]
    organization_name: Annotated[str, Field(max_length=MAX_LENGTH_OF_NAME_VALUE)]


class UserSummary(AdminApiBaseModel):
    id: Annotated[str, Field(max_length=MAX_LENGTH_OF_ID_VALUE, description="The unique ID of the user.")]
    email: Annotated[str, Field(max_length=MAX_LENGTH_OF_EMAIL_VALUE, description="The user's email address.")]
    is_privileged: Annotated[
        bool,
        Field(description="True if the user is privileged (can manage all users and organizations)."),
    ]


class _UserResponseBase(AdminApiBaseModel):
    id: Annotated[str, Field(description="The unique ID of the user.")]
    email: Annotated[str, Field(description="The user's email address.")]
    is_privileged: Annotated[
        bool,
        Field(description="True if the user is privileged (can manage all users and organizations)."),
    ]
    last_logout: Annotated[
        datetime,
        Field(
            description="The time the user last logged out. Session tokens issued before this time are invalid. "
            "Defaults to the unix epoch if the user has never logged out."
        ),
    ]
    has_logged_in: Annotated[
        bool,
        Field(description="True if the user has logged in at least once."),
    ]
    created_at: Annotated[datetime, Field(description="The time the user was created or invited.")]


class UserDetail(_UserResponseBase):
    organizations: Annotated[
        list[OrganizationSummary],
        Field(description="Organizations this user is a member of."),
    ]


class ListUsersResponse(PaginatedResponse, AdminApiBaseModel):
    items: Annotated[list[UserDetail], Field(description="The page of users.")]


class GetUserResponse(_UserResponseBase):
    organizations: Annotated[
        list[OrganizationListItem],
        Field(
            description="Organizations this user is a member of, each with summary counts. Sorted by name ascending."
        ),
    ]


class PatchUserRequest(AdminApiBaseModel):
    is_privileged: Annotated[
        bool | None,
        Field(description="When non-null, sets the user's privileged status. Privileged status is a system-wide flag."),
    ] = None


class CreateUserRequest(AdminApiBaseModel):
    email: Annotated[str, Field(max_length=MAX_LENGTH_OF_EMAIL_VALUE, description="The user's email address.")]


class CreateUserResponse(AdminApiBaseModel):
    id: Annotated[str, Field(max_length=MAX_LENGTH_OF_ID_VALUE, description="The user's unique ID.")]


class SignupSettings(AdminApiBaseModel):
    """Settings controlling whether people without an existing user account may sign in."""

    mode: SignupMode


class GetServerSettingsResponse(AdminApiBaseModel):
    signup: Annotated[SignupSettings, Field(description="Settings controlling who may sign up.")]
    updated_at: Annotated[
        datetime | None, Field(description="When the settings were last changed. Null if they never were.")
    ]


class UpdateServerSettingsRequest(AdminApiBaseModel):
    """Updates installation-wide settings."""

    signup: Annotated[
        SignupSettings | None, Field(description="When present, replaces the settings controlling who may sign up.")
    ] = None


class DomainSettingsSummary(AdminApiBaseModel):
    id: Annotated[str, Field(max_length=MAX_LENGTH_OF_ID_VALUE, description="The unique ID of the domain settings.")]
    domain: Annotated[
        str, Field(max_length=MAX_LENGTH_OF_DOMAIN_VALUE, description="The email address domain, e.g. `example.org`.")
    ]
    allow_signup: Annotated[
        bool,
        Field(
            description=(
                "When true, people whose email address is at this domain may sign up when the sign-up mode is "
                "`existing_and_domains`."
            )
        ),
    ]


class ListDomainSettingsResponse(AdminApiBaseModel):
    items: Annotated[list[DomainSettingsSummary], Field(description="Domain settings, sorted by domain.")]


class CreateDomainSettingsRequest(AdminApiBaseModel):
    domain: Annotated[
        str,
        Field(
            max_length=MAX_LENGTH_OF_DOMAIN_VALUE,
            description=(
                "The email address domain, e.g. `example.org`. Matched exactly: subdomains are not included. "
                "Internationalized domain names must be given in punycode. The domain is lowercased, and one leading "
                "`@` is removed."
            ),
        ),
    ]
    allow_signup: Annotated[
        bool,
        Field(
            description=(
                "When true, people whose email address is at this domain may sign up when the sign-up mode is "
                "`existing_and_domains`."
            )
        ),
    ] = True

    @field_validator("domain")
    @classmethod
    def normalize(cls, v: str) -> str:
        return normalize_domain(v)


class UpdateDomainSettingsRequest(AdminApiBaseModel):
    allow_signup: Annotated[
        bool | None,
        Field(
            description=(
                "When present, sets whether people whose email address is at this domain may sign up when the "
                "sign-up mode is `existing_and_domains`."
            )
        ),
    ] = None


class OrganizationListItem(AdminApiBaseModel):
    id: Annotated[str, Field(max_length=MAX_LENGTH_OF_ID_VALUE, description="The unique ID of the organization.")]
    name: Annotated[str, Field(max_length=MAX_LENGTH_OF_NAME_VALUE, description="The organization's name.")]
    created_at: Annotated[datetime, Field(description="The time the organization was created.")]
    user_count: Annotated[
        int | None,
        Field(
            description=(
                "Number of users that are members of this organization. Null when the caller did not request stats."
            )
        ),
    ] = None
    experiment_count: Annotated[
        int | None,
        Field(
            description=(
                "Number of experiments across all datasources in this organization. Null when the "
                "caller did not request stats."
            )
        ),
    ] = None
    joined_at: Annotated[
        datetime | None,
        Field(
            description=(
                "When listed as part of a specific user's memberships, the time that user joined the "
                "organization. Null in contexts where the listing is not user-scoped."
            )
        ),
    ] = None


class ListOrganizationsResponse(PaginatedResponse, AdminApiBaseModel):
    items: Annotated[list[OrganizationListItem], Field(description="The page of organizations.")]


class EventSummary(AdminApiBaseModel):
    """Describes an event."""

    id: Annotated[str, Field(description="The ID of the event.")]
    created_at: Annotated[datetime, Field(description="The time the event was created.")]
    type: Annotated[str, Field(description="The type of event.")]
    summary: Annotated[str, Field(description="Human-readable summary of the event.")]
    link: Annotated[str | None, Field(description="A navigable link to related information.")] = None
    details: Annotated[dict | None, Field(description="Details")]
    status_icon: Annotated[
        Literal["success", "info", "failure"],
        Field(description="Status icon to display for this event."),
    ] = "info"


class ListOrganizationEventsResponse(PaginatedResponse, AdminApiBaseModel):
    items: list[EventSummary]


class GetOrganizationResponse(AdminApiBaseModel):
    id: Annotated[str, Field(max_length=MAX_LENGTH_OF_ID_VALUE)]
    name: Annotated[str, Field(max_length=MAX_LENGTH_OF_NAME_VALUE)]
    users: list[UserSummary]
    datasources: list[DatasourceSummary]


class AddMemberToOrganizationRequest(AdminApiBaseModel):
    email: Annotated[str, Field(...)]


class ListDatasourcesResponse(AdminApiBaseModel):
    items: Annotated[
        list[DatasourceSummary],
        Field(
            description="Descriptions of the datasources in this organization, ordered in descending order of "
            "frequency of use."
        ),
    ]


class AddExperimentCreatedWebhookRequest(AdminApiBaseModel):
    """Request to add a webhook that is triggered when an experiment is created."""

    type: Literal["experiment.created"] = "experiment.created"
    direction: Literal["inbound", "outbound"] = "outbound"
    name: Annotated[
        str,
        Field(
            max_length=MAX_LENGTH_OF_NAME_VALUE,
            description=(
                "User-friendly name for the webhook. This name is displayed in the UI and helps "
                "identify the webhook's purpose."
            ),
        ),
    ]
    url: Annotated[
        str | None,
        Field(
            max_length=MAX_LENGTH_OF_URL_VALUE,
            description="The HTTP or HTTPS URL that will receive webhook notifications when events occur.",
        ),
    ]

    @field_validator("url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        return validate_webhook_url(v)


class AddTurnJourneysChangedWebhookRequest(AdminApiBaseModel):
    """Request to add a webhook that is triggered when a turn's journeys are changed."""

    type: Literal["turn.journeys_changed"] = "turn.journeys_changed"
    direction: Literal["inbound"] = "inbound"
    name: Annotated[
        str,
        Field(
            max_length=MAX_LENGTH_OF_NAME_VALUE,
            description=(
                "User-friendly name for the webhook. This name is displayed in the UI and helps "
                "identify the webhook's purpose."
            ),
        ),
    ]


AddWebhookToOrganizationRequest = Annotated[
    AddExperimentCreatedWebhookRequest | AddTurnJourneysChangedWebhookRequest,
    Field(discriminator="type"),
]


class WebhookSummary(AdminApiBaseModel):
    """Summarizes a Webhook configuration for an organization."""

    id: Annotated[str, Field(description="The ID of the newly created webhook.")]
    type: str
    direction: str
    name: str
    url: str | None = None
    auth_token: Annotated[
        str | None,
        Field(
            description=(
                "The value of the Webhook-Token: header that will be sent with the "
                "request to the configured URL or received from an inbound webhook."
            )
        ),
    ]


class AddWebhookToOrganizationResponse(WebhookSummary):
    """Information on the successfully created webhook."""


class UpdateOrganizationWebhookRequest(AdminApiBaseModel):
    """Request to update a webhook's name and URL."""

    name: Annotated[
        str,
        Field(
            max_length=MAX_LENGTH_OF_NAME_VALUE,
            description=(
                "User-friendly name for the webhook. This name is displayed in the UI and helps "
                "identify the webhook's purpose."
            ),
        ),
    ]
    url: Annotated[
        str,
        Field(
            max_length=MAX_LENGTH_OF_URL_VALUE,
            description="The HTTP or HTTPS URL that will receive webhook notifications when events occur.",
        ),
    ]

    @field_validator("url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        return validate_webhook_url(v)


class ListWebhooksResponse(AdminApiBaseModel):
    items: list[WebhookSummary]


class Hidden(AdminApiBaseModel):
    """Hidden represents a credential that is intentionally omitted."""

    type: Literal["hidden"] = "hidden"


class RevealedStr(AdminApiBaseModel):
    """RevealedStr contains a credential."""

    type: Literal["revealed"] = "revealed"
    value: str = Field(repr=False)


class GcpServiceAccount(AdminApiBaseModel):
    """Describes a Google Cloud Platform service account."""

    type: Literal["serviceaccountinfo"] = "serviceaccountinfo"
    content: GcpServiceAccountBlob = Field(repr=False)


class PostgresDsn(AdminApiBaseModel):
    """PostgresDsn describes a connection to a Postgres-compatible database."""

    type: Literal["postgres"] = "postgres"

    host: str
    port: Annotated[int, Ge(1024), Le(65535)]
    user: str
    password: Annotated[
        RevealedStr | Hidden,
        Field(
            discriminator="type",
            description=(
                "This value must be a RevealedStr when creating the datasource or when updating a "
                "datasource's credentials. It may be a Hidden when updating a datasource. When hidden, "
                "the existing credentials are retained. The existing credentials are only retained for the "
                "connection that they were entered for: a RevealedStr is required when the update changes the "
                "host, port, user or dbname of the datasource, or weakens its sslmode."
            ),
        ),
    ]
    dbname: str
    sslmode: Literal["disable", "require", "verify-ca", "verify-full"]
    search_path: str | None


class RedshiftDsn(AdminApiBaseModel):
    """RedshiftDsn describes a connection to a Redshift database."""

    type: Literal["redshift"] = "redshift"

    host: str
    port: Annotated[int, Ge(1024), Le(65535)]
    user: str
    password: Annotated[
        RevealedStr | Hidden,
        Field(
            discriminator="type",
            description=(
                "This value must be a RevealedStr when creating the datasource or when updating a "
                "datasource's credentials. It may be a Hidden when updating a datasource. When hidden, "
                "the existing credentials are retained. The existing credentials are only retained for the "
                "connection that they were entered for: a RevealedStr is required when the update changes the "
                "host, port, user or dbname of the datasource."
            ),
        ),
    ]
    dbname: str
    search_path: str | None


class BqDsn(AdminApiBaseModel):
    """BqDsn describes a connection to a BigQuery database."""

    type: Literal["bigquery"] = "bigquery"

    project_id: Annotated[
        str,
        Field(
            description="The Google Cloud Project ID containing the dataset.",
            min_length=6,
            max_length=30,
            pattern=r"^[a-z0-9-]+$",
        ),
    ]
    dataset_id: Annotated[
        str,
        Field(
            description="The dataset name.",
            min_length=1,
            max_length=1024,
            pattern=r"^[a-zA-Z0-9_]+$",
        ),
    ]

    credentials: Annotated[
        GcpServiceAccount | Hidden,
        Field(
            discriminator="type",
            description=(
                "This value must be a GcpServiceAccount when creating the datasource or when updating a "
                "datasource's credentials. It may be a Hidden when updating a datasource. When hidden, "
                "the existing credentials are retained."
            ),
        ),
    ]


class GoogleSheetsDsn(AdminApiBaseModel):
    """Google Sheets connector using the server's GCP service account, which adds one tab per committed experiment."""

    type: Literal["google_sheets"] = "google_sheets"
    spreadsheet_url: Annotated[str, Field(max_length=MAX_LENGTH_OF_URL_VALUE)]

    @field_validator("spreadsheet_url")
    @classmethod
    def validate_spreadsheet_url(cls, value: str) -> str:
        parse_spreadsheet_url(value)
        return value


class ApiOnlyDsn(AdminApiBaseModel):
    """ApiOnlyDsn describes a datasource where data is included in Evidential API requests."""

    type: Literal["api_only"] = "api_only"


type Dsn = Annotated[ApiOnlyDsn | PostgresDsn | BqDsn | RedshiftDsn | GoogleSheetsDsn, Field(discriminator="type")]


ENABLE_FIELD_SUMMARIES_DESCRIPTION = (
    "Whether field values may be read from the data warehouse, and stored encrypted, as hints for building filters."
)


class CreateDatasourceRequest(AdminApiBaseModel):
    organization_id: Annotated[str, Field(max_length=MAX_LENGTH_OF_ID_VALUE)]
    name: Annotated[str, Field(...)]
    dsn: Dsn
    enable_field_summaries: Annotated[
        bool | None,
        Field(description=f"{ENABLE_FIELD_SUMMARIES_DESCRIPTION} When omitted, the server's default is used."),
    ] = None


class UpdateDatasourceRequest(AdminApiBaseModel):
    name: Annotated[str | None, Field(max_length=MAX_LENGTH_OF_NAME_VALUE)] = None
    dsn: Dsn | None = None
    enable_field_summaries: Annotated[
        bool | None,
        Field(description=f"{ENABLE_FIELD_SUMMARIES_DESCRIPTION} When omitted, the setting is unchanged."),
    ] = None


class CreateDatasourceResponse(AdminApiBaseModel):
    id: Annotated[str, Field(max_length=MAX_LENGTH_OF_ID_VALUE)]


class GetDatasourceResponse(AdminApiBaseModel):
    id: Annotated[str, Field(max_length=MAX_LENGTH_OF_ID_VALUE)]
    name: Annotated[str, Field(max_length=MAX_LENGTH_OF_NAME_VALUE)]
    dsn: Dsn
    organization_id: Annotated[str, Field(max_length=MAX_LENGTH_OF_ID_VALUE)]
    organization_name: Annotated[str, Field(max_length=MAX_LENGTH_OF_NAME_VALUE)]
    enable_field_summaries: Annotated[bool, Field(description=ENABLE_FIELD_SUMMARIES_DESCRIPTION)]


class InspectDatasourceResponse(ApiBaseModel):
    tables: list[str]


class FieldMetadata(ApiBaseModel):
    """Concise summary of fields in the table."""

    field_name: FieldName
    data_type: DataType
    description: Annotated[str, Field(max_length=MAX_LENGTH_OF_DESCRIPTION_VALUE)]


class InspectDatasourceTableResponse(ApiBaseModel):
    """Describes a table in the datasource."""

    primary_key_fields: Annotated[list[str], Field(description="Fields that are primary keys.")]
    detected_unique_id_fields: Annotated[
        list[str],
        Field(description="Fields that are possibly candidates for unique IDs."),
    ]
    fields: Annotated[list[FieldMetadata], Field(description="Fields in the table.")]
    display_name: Annotated[
        str | None,
        Field(description="Human-readable Google Sheets tab name."),
    ] = None


class FieldValueCount(ApiBaseModel):
    """A value of a field and the number of rows having it."""

    value: Annotated[str, Field(description="The value, as a string.")]
    count: Annotated[int, Field(description="The number of rows having this value.")]


class ExemplarsSummary(ApiBaseModel):
    """The most frequent non-null values of a string field."""

    type: Literal["exemplars"] = "exemplars"
    values: Annotated[
        list[FieldValueCount],
        Field(description="The most frequent non-null values, most frequent first."),
    ]
    truncated: Annotated[bool, Field(description="True when the field has more distinct values than are listed.")]
    approx_distinct: Annotated[
        int,
        Field(description="The number of distinct non-null values."),
    ]


type ExtentValue = Annotated[
    int | FiniteFloat | str | None,
    Field(
        description=(
            "The form depends on the field's data type:\n"
            "- integer, double precision, and numeric: a number.\n"
            "- bigint: the number as a string, because it may exceed the precision of a JSON number.\n"
            "- date and timestamp: an ISO 8601 string.\n\n"
            "Null when the field has no non-null values, or the value is not a finite number or date."
        ),
    ),
]


class ExtentSummary(ApiBaseModel):
    """The range of the non-null values of a numeric, date, or timestamp field."""

    type: Literal["extent"] = "extent"
    min: ExtentValue
    max: ExtentValue
    null_count: Annotated[int, Field(description="The number of rows where the field is NULL.")]


class BooleanSummary(ApiBaseModel):
    """The number of rows having each value of a boolean field."""

    type: Literal["boolean"] = "boolean"
    true_count: Annotated[int, Field(description="The number of rows where the field is true.")]
    false_count: Annotated[int, Field(description="The number of rows where the field is false.")]
    null_count: Annotated[int, Field(description="The number of rows where the field is NULL.")]


class NoSummary(ApiBaseModel):
    """No summary is available for the field."""

    type: Literal["none"] = "none"
    reason: NoSummaryReason


type FieldSummary = Annotated[
    ExemplarsSummary | ExtentSummary | BooleanSummary | NoSummary, Field(discriminator="type")
]


class InspectFieldResponse(ApiBaseModel):
    """Summarizes the values of one field of a table, as hints for building filters.

    Filters may use values that the summary does not list.
    """

    summary: FieldSummary


class ApiKeySummary(AdminApiBaseModel):
    id: Annotated[str, Field(max_length=MAX_LENGTH_OF_ID_VALUE)]
    datasource_id: Annotated[str, Field(max_length=MAX_LENGTH_OF_ID_VALUE)]
    organization_id: Annotated[str, Field(max_length=MAX_LENGTH_OF_ID_VALUE)]
    organization_name: Annotated[str, Field(max_length=MAX_LENGTH_OF_NAME_VALUE)]


class ListApiKeysResponse(AdminApiBaseModel):
    items: list[ApiKeySummary]


class CreateApiKeyResponse(AdminApiBaseModel):
    id: Annotated[str, Field(max_length=MAX_LENGTH_OF_ID_VALUE)]
    datasource_id: Annotated[str, Field(...)]
    key: Annotated[str, Field(...)]


class GetExperimentForUiResponse(AdminApiBaseModel):
    """Experiment configuration for the admin UI."""

    config: Annotated[ExperimentConfig, Field()]
    experiment_schema: Annotated[
        ParticipantsSchema | None,
        Field(
            description="If available, the schema information (fields used, data types) for this experiment. "
            "This field is null for experiments that only use an 'API Only' datasource."
        ),
    ]


class UpdateExperimentRequest(AdminApiBaseModel):
    """Defines the subset of fields that can be updated for an experiment after creation."""

    name: Annotated[str | None, Field(max_length=MAX_LENGTH_OF_NAME_VALUE)] = None
    description: Annotated[str | None, Field(max_length=MAX_LENGTH_OF_DESCRIPTION_VALUE)] = None
    design_url: Annotated[str | None, Field(max_length=MAX_LENGTH_OF_URL_VALUE)] = None
    start_date: Annotated[AwareDatetime | None, Field()] = None
    end_date: Annotated[
        AwareDatetime | None,
        Field(
            description=(
                "New end date. Must be after the start date and at least "
                f"{precisedelta(MIN_TIME_UNTIL_NEW_END_DATE, minimum_unit='minutes')} from now. "
                "If the experiment stopped making "
                "new assignments because its previous end date passed, a later end date resumes them."
            )
        ),
    ] = None

    impact: Annotated[Impact | None, Field()] = None
    decision: Annotated[str | None, Field()] = None

    @field_validator("design_url")
    @classmethod
    def validate_design_url(cls, design_url: str | None) -> str | None:
        if design_url is None:
            return design_url
        if design_url == "":
            return design_url
        return str(ConstrainedUrl(design_url))


class UpdateArmRequest(AdminApiBaseModel):
    """Defines the subset of fields that can be updated for an Arm after creation."""

    name: Annotated[str | None, Field(max_length=MAX_LENGTH_OF_NAME_VALUE)] = None
    description: Annotated[str | None, Field(max_length=MAX_LENGTH_OF_DESCRIPTION_VALUE)] = None


class DeleteExperimentDataRequest(AdminApiBaseModel):
    """Request to delete specific data associated with an experiment."""

    assignments: Annotated[bool | None, Field(description="Delete related participant assignments.")] = None
    snapshots: Annotated[bool | None, Field(description="Delete related snapshots.")] = None


class CreateFeedbackRequest(AdminApiBaseModel):
    text: Annotated[
        str,
        Field(
            min_length=1,
            max_length=MAX_LENGTH_OF_FEEDBACK_TEXT,
            description="The feedback or question.",
        ),
    ]
    tags: Annotated[
        list[FeedbackTag],
        Field(
            max_length=MAX_NUMBER_OF_FEEDBACK_TAGS,
            description="The areas of Evidential the feedback is about. Repeated tags are removed.",
        ),
    ] = []

    @field_validator("text")
    @classmethod
    def normalize_text(cls, v: str) -> str:
        """Strips surrounding whitespace and rejects text that is only whitespace."""
        v = v.strip()
        if not v:
            raise ValueError("Feedback text must not be empty.")
        return v

    @field_validator("tags")
    @classmethod
    def dedupe_tags(cls, v: list[FeedbackTag]) -> list[FeedbackTag]:
        """Removes repeated tags, keeping the first occurrence of each."""
        return list(dict.fromkeys(v))


class UpdateFeedbackRequest(AdminApiBaseModel):
    resolved: Annotated[bool, Field(description="Marks the feedback resolved (true) or not resolved (false).")]


class FeedbackSummary(AdminApiBaseModel):
    id: Annotated[str, Field(description="The unique ID of the feedback.")]
    organization_id: Annotated[str, Field(description="The organization the feedback was sent from.")]
    organization_name: Annotated[str, Field(description="The name of the organization the feedback was sent from.")]
    created_at: Annotated[datetime, Field(description="When the feedback was sent.")]
    updated_at: Annotated[datetime, Field(description="When the feedback was last changed.")]
    text: Annotated[str, Field(description="The feedback or question.")]
    tags: Annotated[list[FeedbackTag], Field(description="The areas of Evidential the feedback is about.")]
    resolved: Annotated[bool, Field(description="Whether the feedback has been marked resolved.")]
    resolved_at: Annotated[datetime | None, Field(description="When the feedback was marked resolved.")]
    author_email: Annotated[
        str | None,
        Field(description="The author's email address. Null when the author's user account has been deleted."),
    ]
    author_deleted: Annotated[bool, Field(description="True when the author's user account has been deleted.")]


class ListFeedbackResponse(PaginatedResponse, AdminApiBaseModel):
    items: Annotated[list[FeedbackSummary], Field(description="The page of feedback, newest first.")]
