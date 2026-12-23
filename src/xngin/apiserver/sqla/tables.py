"""Defines our app db tables and models using the SQLAlchemy ORM."""

import json
import secrets
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, ClassVar, Literal, Self

import sqlalchemy
from pydantic import TypeAdapter
from sqlalchemy import Boolean, CheckConstraint, Float, ForeignKey, ForeignKeyConstraint, Index, Numeric, String
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeEngine

from xngin.apiserver.limits import MAX_LENGTH_OF_FEEDBACK_TEXT
from xngin.apiserver.settings import DatasourceConfig, EncryptedDsn
from xngin.events import EventDataTypes
from xngin.xsecrets import secretservice

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def unique_id_factory(prefix: str):
    def generate() -> str:
        return prefix + "_" + "".join([secrets.choice(ALPHABET) for _ in range(16)])

    return generate


arm_id_factory = unique_id_factory("arm")
datasource_id_factory = unique_id_factory("ds")
domain_settings_id_factory = unique_id_factory("d")
event_id_factory = unique_id_factory("evt")
experiment_id_factory = unique_id_factory("exp")
experiment_filter_id_factory = unique_id_factory("eflt")
feedback_id_factory = unique_id_factory("fb")
organization_id_factory = unique_id_factory("o")
snapshot_id_factory = unique_id_factory("sn")
task_id_factory = unique_id_factory("task")
user_id_factory = unique_id_factory("u")
webhook_id_factory = unique_id_factory("wh")
context_id_factory = unique_id_factory("ctx")

# Describes the status of a snapshot. SQLAlchemy will represent this Literal type as a string type.
type SnapshotStatus = Literal["success", "failed"]

type SignupMode = Literal["existing", "existing_and_domains", "anyone"]

# The longest email address the users table can store.
MAX_LENGTH_OF_USER_EMAIL = 255

# The primary key of the only row permitted in the server_settings table.
SERVER_SETTINGS_ID = "singleton"


class Base(DeclarativeBase):
    # See https://docs.sqlalchemy.org/en/20/orm/declarative_tables.html#customizing-the-type-map
    # Type borrowed from sqlalchemy.orm.decl_api.
    type_annotation_map: ClassVar[dict[Any, TypeEngine[Any]]] = {
        datetime: sqlalchemy.TIMESTAMP(timezone=True),
        SnapshotStatus: sqlalchemy.String(16),
        SignupMode: sqlalchemy.String(32),
    }

    def to_dict(self):
        """Quick and dirty dump to dict for debugging."""
        return {column.name: getattr(self, column.name) for column in self.__table__.columns}


class ApiKey(Base):
    """Stores API keys. Each API key grants access to a single datasource."""

    __tablename__ = "apikeys"

    id: Mapped[str] = mapped_column(primary_key=True)
    key: Mapped[str] = mapped_column(unique=True)
    datasource_id: Mapped[str] = mapped_column(ForeignKey("datasources.id", ondelete="CASCADE"))

    created_at: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())
    updated_at: Mapped[datetime] = mapped_column(
        server_default=sqlalchemy.sql.func.now(),
        onupdate=sqlalchemy.sql.func.now(),
    )

    datasource: Mapped[Datasource] = relationship(back_populates="api_keys")


class Organization(Base):
    """Represents an organization that has users and can own datasources."""

    __tablename__ = "organizations"

    id: Mapped[str] = mapped_column(primary_key=True, default=organization_id_factory)
    name: Mapped[str] = mapped_column(String(255))

    created_at: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())
    updated_at: Mapped[datetime] = mapped_column(
        server_default=sqlalchemy.sql.func.now(),
        onupdate=sqlalchemy.sql.func.now(),
    )

    arms: Mapped[list[Arm]] = relationship(back_populates="organization", cascade="all, delete-orphan")
    users: Mapped[list[User]] = relationship(secondary="user_organizations", back_populates="organizations")
    datasources: Mapped[list[Datasource]] = relationship(back_populates="organization", cascade="all, delete-orphan")
    events: Mapped[list[Event]] = relationship(back_populates="organization", cascade="all, delete-orphan")
    webhooks: Mapped[list[Webhook]] = relationship(back_populates="organization", cascade="all, delete-orphan")
    feedback: Mapped[list[Feedback]] = relationship(back_populates="organization", cascade="all, delete-orphan")
    # We allow only 1 Turn connection per organization
    turn_connection: Mapped[TurnConnection | None] = relationship(
        back_populates="organization", cascade="all, delete-orphan", uselist=False
    )


class Webhook(Base):
    """Represents an API webhook.

    The bodies of the outbound webhooks are defined by types in src.xngin.apiserver.webhooks.
    """

    __tablename__ = "webhooks"

    id: Mapped[str] = mapped_column(primary_key=True, default=webhook_id_factory)
    # User-friendly name for the webhook
    name: Mapped[str] = mapped_column(server_default="")
    # direction of webhook
    direction: Mapped[str] = mapped_column(server_default="outbound")
    # The type of webhook; e.g. experiment.created. These are user-visible arbitrary strings.
    type: Mapped[str] = mapped_column()
    # The URL to post the event to. The payload body depends on the type of webhook.
    url: Mapped[str | None] = mapped_column()
    # The token that will be sent in the Webhook-Token header.
    auth_token: Mapped[str | None] = mapped_column()

    organization_id: Mapped[str] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"))

    created_at: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())
    updated_at: Mapped[datetime] = mapped_column(
        server_default=sqlalchemy.sql.func.now(),
        onupdate=sqlalchemy.sql.func.now(),
    )

    organization: Mapped[Organization] = relationship(back_populates="webhooks")
    experiments: Mapped[list[Experiment]] = relationship(secondary="experiment_webhooks", back_populates="webhooks")


class TurnConnection(Base):
    """Stores an organization's connection to a Turn.io workspace.

    One connection per organization. The API token is encrypted at rest; call
    get_turn_api_token() to retrieve the plaintext when making outbound requests
    to Turn, and set_turn_api_token() to configure or rotate it.

    Also stores a list of Journeys retrieved from the Turn API
    """

    __tablename__ = "turn_connections"

    organization_id: Mapped[str] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"), primary_key=True)
    encrypted_turn_api_token: Mapped[str] = mapped_column()
    turn_api_token_preview: Mapped[str] = mapped_column(String(4))

    journeys_dict: Mapped[dict | None] = mapped_column(postgresql.JSONB(none_as_null=True))

    created_at: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())
    updated_at: Mapped[datetime] = mapped_column(
        server_default=sqlalchemy.sql.func.now(),
        onupdate=sqlalchemy.sql.func.now(),
    )

    organization: Mapped[Organization] = relationship(back_populates="turn_connection")

    def set_turn_api_token(self, token: str) -> Self:
        """Encrypts and stores the Turn.io API token, records its preview."""
        self.encrypted_turn_api_token = secretservice.get_symmetric().encrypt(token, f"turn.{self.organization_id}")
        self.turn_api_token_preview = token[-4:]
        return self

    def get_turn_api_token(self) -> str:
        """Decrypts and returns the plaintext Turn.io API token."""
        return secretservice.get_symmetric().decrypt(self.encrypted_turn_api_token, f"turn.{self.organization_id}")


class ExperimentTurnConfig(Base):
    """Stores the arm->journey mapping for an experiment served via the Evidential Turn App.

    One row per experiment. The Turn App reads this mapping (via a public API endpoint) to
    resolve an Evidential arm assignment to the Turn.io journey UUID it should start.
    """

    __tablename__ = "experiment_turn_configs"

    experiment_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("experiments.id", ondelete="CASCADE"), primary_key=True
    )
    # JSON object of the form {"<arm_id>": "<turn_journey_uuid>"}.
    arm_journey_map: Mapped[dict] = mapped_column(postgresql.JSONB)

    created_at: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())
    updated_at: Mapped[datetime] = mapped_column(
        server_default=sqlalchemy.sql.func.now(),
        onupdate=sqlalchemy.sql.func.now(),
    )

    experiment: Mapped[Experiment] = relationship(back_populates="turn_config")


class Event(Base):
    """Represents events that occur in an organization.

    All .data values should correspond to a Pydantic type defined in the xngin.events module.
    """

    __tablename__ = "events"

    id: Mapped[str] = mapped_column(primary_key=True, default=event_id_factory)
    created_at: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())
    # The type of event. E.g. `experiment.created`
    type: Mapped[str] = mapped_column()
    # The event payload. This will always be a JSON object with a `type` field.
    data: Mapped[dict] = mapped_column(postgresql.JSONB)

    organization_id: Mapped[str] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"))
    organization: Mapped[Organization] = relationship(back_populates="events")

    def set_data(self, data: EventDataTypes):
        as_json = data.model_dump_json()
        TypeAdapter(EventDataTypes).validate_json(as_json)
        self.data = json.loads(as_json)
        return self

    def get_data(self) -> EventDataTypes:
        return TypeAdapter(EventDataTypes).validate_python(self.data)

    __table_args__ = (Index("event_stream", "organization_id", created_at),)


class Feedback(Base):
    """Feedback, or a request for help, that a member of an organization sent about Evidential.

    Any member may send feedback; only privileged users may read, resolve, or delete it.
    """

    __tablename__ = "feedback"

    id: Mapped[str] = mapped_column(primary_key=True, default=feedback_id_factory)
    organization_id: Mapped[str] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"))
    # User ID can be None if the user is deleted
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    text: Mapped[str] = mapped_column(String(MAX_LENGTH_OF_FEEDBACK_TEXT))
    tags: Mapped[list[str]] = mapped_column(ARRAY(String(64)), server_default="{}")
    resolved_at: Mapped[datetime | None] = mapped_column()

    created_at: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())
    updated_at: Mapped[datetime] = mapped_column(
        server_default=sqlalchemy.sql.func.now(),
        onupdate=sqlalchemy.sql.func.now(),
    )

    organization: Mapped[Organization] = relationship(back_populates="feedback")
    user: Mapped[User | None] = relationship()

    __table_args__ = (Index("ix_feedback_org_created", "organization_id", created_at),)


class Task(Base):
    """Represents a task in the task queue."""

    __tablename__ = "tasks"

    id: Mapped[str] = mapped_column(primary_key=True, default=task_id_factory)
    created_at: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())
    updated_at: Mapped[datetime] = mapped_column(
        server_default=sqlalchemy.sql.func.now(),
        onupdate=sqlalchemy.sql.func.now(),
    )
    # The type of task. E.g. `experiment.created`
    task_type: Mapped[str] = mapped_column()
    # Status of the task: 'pending', 'running', 'success', or 'dead'.
    status: Mapped[str] = mapped_column(server_default="pending")
    # Time until which the task should not be processed. Defaults to created_at.
    embargo_until: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())
    # Number of times this task has been retried.
    retry_count: Mapped[int] = mapped_column(server_default="0")
    # The task payload. This will be a JSON object with task-specific data.
    payload: Mapped[dict | None] = mapped_column(postgresql.JSONB(none_as_null=True))
    # An optional informative message about the state of this task.
    message: Mapped[str | None] = mapped_column()

    # The queue claims the oldest pending or stale running task and sweeps for orphaned running tasks. Finished rows
    # are never deleted, so only the live ones are indexed.
    __table_args__ = (
        Index(
            "idx_tasks_active",
            "created_at",
            # Written as an OR rather than IN, which Postgres rewrites on every round trip and so makes Atlas emit
            # a spurious migration each time.
            postgresql_where=sqlalchemy.text("status = 'pending' OR status = 'running'"),
        ),
    )


class User(Base):
    """Represents a user."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(primary_key=True, default=user_id_factory)
    email: Mapped[str] = mapped_column(String(MAX_LENGTH_OF_USER_EMAIL), unique=True)

    # iss and sub will be None only for users that have been invited but have not yet logged in for the first time.
    iss: Mapped[str | None] = mapped_column(String(255))
    sub: Mapped[str | None] = mapped_column(String(255))

    # Session tokens issued (iat) before last_logout are not considered valid for this user.
    last_logout: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.to_timestamp(0))

    # True when this user is considered to be privileged.
    is_privileged: Mapped[bool] = mapped_column(server_default=sqlalchemy.sql.false())

    created_at: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())
    updated_at: Mapped[datetime] = mapped_column(
        server_default=sqlalchemy.sql.func.now(),
        onupdate=sqlalchemy.sql.func.now(),
    )

    organizations: Mapped[list[Organization]] = relationship(secondary="user_organizations", back_populates="users")

    __table_args__ = (Index("ix_users_email_lower", sqlalchemy.func.lower(email), unique=True),)


class ServerSettings(Base):
    """Installation-wide settings, stored in a single row

    If the row is missing, defaults should be applied.
    """

    __tablename__ = "server_settings"
    __table_args__ = (CheckConstraint("id = 'singleton'", name="ck_server_settings_singleton"),)

    id: Mapped[str] = mapped_column(String(16), primary_key=True, default=SERVER_SETTINGS_ID)
    # How users without an existing users row are treated when they sign in.
    signup_mode: Mapped[SignupMode] = mapped_column(server_default="existing")
    created_at: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())
    updated_at: Mapped[datetime] = mapped_column(
        server_default=sqlalchemy.sql.func.now(),
        onupdate=sqlalchemy.sql.func.now(),
    )


class DomainSettings(Base):
    """Settings for an email address domain."""

    __tablename__ = "domain_settings"
    __table_args__ = (CheckConstraint("domain = lower(domain)", name="ck_domain_settings_domain_lowercase"),)

    id: Mapped[str] = mapped_column(primary_key=True, default=domain_settings_id_factory)
    domain: Mapped[str] = mapped_column(String(128), unique=True)
    # When true, users whose email address is at this domain may sign up when signup_mode is existing_and_domains.
    allow_signup: Mapped[bool] = mapped_column(server_default=sqlalchemy.sql.true())

    created_at: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())
    updated_at: Mapped[datetime] = mapped_column(
        server_default=sqlalchemy.sql.func.now(),
        onupdate=sqlalchemy.sql.func.now(),
    )


class UserOrganization(Base):
    """Maps a User to an Organization."""

    __tablename__ = "user_organizations"

    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    organization_id: Mapped[str] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"), primary_key=True)

    created_at: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())

    organization: Mapped[Organization] = relationship(viewonly=True)
    user: Mapped[User] = relationship(viewonly=True)


class ExperimentWebhook(Base):
    """Maps an Experiment to a Webhook for many-to-many relationship."""

    __tablename__ = "experiment_webhooks"

    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id", ondelete="CASCADE"), primary_key=True)
    webhook_id: Mapped[str] = mapped_column(ForeignKey("webhooks.id", ondelete="CASCADE"), primary_key=True)

    experiment: Mapped[Experiment] = relationship(viewonly=True)
    webhook: Mapped[Webhook] = relationship(viewonly=True)


class Datasource(Base):
    """Stores a DatasourceConfig and maps it to an Organization.

    When creating a Datasource entity, take care to manually set the id column value before calling .set_config(). This
    is important because we need the primary key before we encrypt the datasource config.
    """

    __tablename__ = "datasources"

    id: Mapped[str] = mapped_column(primary_key=True, default=datasource_id_factory)
    name: Mapped[str] = mapped_column(String(255))
    organization_id: Mapped[str] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"))
    # JSON serialized form of DatasourceConfig
    config: Mapped[dict] = mapped_column(postgresql.JSONB)

    # List of table names available in this datasource
    table_list: Mapped[list[str] | None] = mapped_column(postgresql.JSONB(none_as_null=True))
    # Timestamp of the last update to `inspected_tables`
    table_list_updated: Mapped[datetime | None] = mapped_column()

    # True when field values may be read from the data warehouse and stored in DatasourceFieldsInspected.
    enable_field_summaries: Mapped[bool] = mapped_column(server_default=sqlalchemy.sql.false())

    created_at: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())
    updated_at: Mapped[datetime] = mapped_column(
        server_default=sqlalchemy.sql.func.now(),
        onupdate=sqlalchemy.sql.func.now(),
    )

    organization: Mapped[Organization] = relationship(back_populates="datasources")
    api_keys: Mapped[list[ApiKey]] = relationship(back_populates="datasource", cascade="all, delete-orphan")
    experiments: Mapped[list[Experiment]] = relationship(back_populates="datasource", cascade="all, delete-orphan")

    def get_config(self) -> DatasourceConfig:
        """Deserializes the config field into a DatasourceConfig."""
        config: DatasourceConfig = TypeAdapter(DatasourceConfig).validate_python(self.config)
        if isinstance(config.dwh, EncryptedDsn):
            config = config.model_copy(update={"dwh": config.dwh.decrypt(self.id)})
        return config

    def set_config(self, config: DatasourceConfig) -> Self:
        """Sets the config field to the serialized DatasourceConfig.

        Raises ValidationError if the config is invalid.
        """
        if isinstance(config.dwh, EncryptedDsn):
            config = config.model_copy(update={"dwh": config.dwh.encrypt(self.id)})

        # Round-trip the new model through validation so that we can validate it before committing it to the database.
        # This will raise if there is an error.
        TypeAdapter(DatasourceConfig).validate_python(config.model_dump())
        self.config = config.model_dump()
        return self

    def set_table_list(self, tables: list[str] | None) -> Self:
        if tables is None:
            self.table_list = None
            self.table_list_updated = None
        else:
            self.table_list = tables
            self.table_list_updated = datetime.now(UTC)
        return self

    def clear_table_list(self) -> Self:
        return self.set_table_list(None)


class DatasourceTablesInspected(Base):
    """Stores details of the most recent listing of tables in a datasource."""

    __tablename__ = "datasource_tables_inspected"

    datasource_id: Mapped[str] = mapped_column(ForeignKey("datasources.id", ondelete="CASCADE"), primary_key=True)
    table_name: Mapped[str] = mapped_column(primary_key=True)

    # Serialized InspectDatasourceTablesResponse.
    response: Mapped[dict | None] = mapped_column(postgresql.JSONB(none_as_null=True))
    # Timestamp of the last update to `response`
    response_last_updated: Mapped[datetime | None] = mapped_column()


class DatasourceFieldsInspected(Base):
    """Stores the most recent summary of the values of a field in a datasource table.

    Summaries may list string values, which are customer data, so the response is encrypted at rest. Rows are deleted
    when the datasource is updated, so a summary never outlives the connection settings it came from.
    """

    __tablename__ = "datasource_fields_inspected"

    datasource_id: Mapped[str] = mapped_column(ForeignKey("datasources.id", ondelete="CASCADE"), primary_key=True)
    table_name: Mapped[str] = mapped_column(primary_key=True)
    field_name: Mapped[str] = mapped_column(primary_key=True)

    # InspectFieldResponse as JSON, encrypted with an AAD naming the datasource, table, and field.
    encrypted_response: Mapped[str] = mapped_column()
    # The DataType the field had when it was summarized. Null if the summary timed out or was too large to compute,
    # because the type may not have been read yet.
    data_type: Mapped[str | None] = mapped_column()
    # Timestamp of the last update to `encrypted_response`
    response_last_updated: Mapped[datetime] = mapped_column()
    # The distinct-value cutoff the summary was computed with. A summary computed with another cutoff is recomputed.
    max_distinct: Mapped[int] = mapped_column()


class ArmAssignment(Base):
    """Stores experiment treatment assignments.

    experiment_id and arm_id intentionally omit ForeignKey constraints. Bulk COPY of 1M
    assignment rows is ~2.5x slower with FK triggers enabled (~14s vs ~6s), and the
    referenced experiment/arm rows are always written by the same code path. SA-level
    cascade="all, delete-orphan" on Experiment.arm_assignments handles ORM deletes.
    """

    __tablename__ = "arm_assignments"

    experiment_id: Mapped[str] = mapped_column(String(length=36), primary_key=True)
    participant_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    cluster_key: Mapped[str | None] = mapped_column(String(255))
    arm_id: Mapped[str] = mapped_column(String(36))
    # JSON serialized form of a list of Strata objects (from Assignment.strata).
    strata: Mapped[list[dict[str, str]]] = mapped_column(postgresql.JSONB)
    created_at: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())

    def strata_names(self) -> list[str]:
        """Returns the names of the strata fields."""
        return [s["field_name"] for s in self.strata]

    def strata_values(self) -> list[str]:
        """Returns the values of the strata fields as strings."""
        return [s["strata_value"] for s in self.strata]


class Experiment(Base):
    """Stores experiment metadata.

    Use the ExperimentStorageConverter to set/get the different JSONB columns with the appropriate
    storage models, as well as derive other API types from the Experiment db record.
    """

    __tablename__ = "experiments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=experiment_id_factory)
    datasource_id: Mapped[str] = mapped_column(String(255), ForeignKey("datasources.id", ondelete="CASCADE"))

    experiment_type: Mapped[str] = mapped_column()
    # The table within the datasource backing this experiment. For Google Sheets this is a tab ID:
    # the source tab at design time, replaced by the experiment's own outcomes tab on commit
    # (see commit_experiment_impl).
    datasource_table: Mapped[str | None] = mapped_column(String(255))
    name: Mapped[str] = mapped_column(String(255))
    # Describe your experiment and hypothesis here.
    description: Mapped[str] = mapped_column(String(2000))
    # Allow an explicit link to a more explicit experiment design doc.
    design_url: Mapped[str] = mapped_column(server_default="")

    # The experiment state should be one of xngin.apiserver.routers.common_enums.ExperimentState.
    state: Mapped[str]
    # Target start date of the experiment. Denormalized from design_spec.
    start_date: Mapped[datetime] = mapped_column()
    # Target end date of the experiment. Denormalized from design_spec.
    end_date: Mapped[datetime] = mapped_column()
    # The timestamp when experiment assignment was stopped. New participants cannot be assigned.
    stopped_assignments_at: Mapped[datetime | None] = mapped_column()
    # The reason assignments were stopped. See xngin.apiserver.routers.common_enums.StopAssignmentReason.
    stopped_assignments_reason: Mapped[str | None] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())
    updated_at: Mapped[datetime] = mapped_column(
        server_default=sqlalchemy.sql.func.now(), onupdate=sqlalchemy.sql.func.now()
    )

    # Bandit config params
    n_trials: Mapped[int] = mapped_column(server_default="0")
    prior_type: Mapped[str | None] = mapped_column()
    reward_type: Mapped[str | None] = mapped_column()

    enable_autofail: Mapped[bool] = mapped_column(server_default=sqlalchemy.sql.false())
    autofail_window: Mapped[int] = mapped_column(server_default="24")
    autofail_outcome_value: Mapped[float] = mapped_column(server_default="0.0")
    # Keep None for the update frequency (and let the system use a default). Required for backward compatibility.
    update_frequency_hours: Mapped[int | None] = mapped_column()

    # Frequentist config params
    # JSON serialized form of a PowerResponse. Not required since some experiments may not have data to run
    # power analyses.
    power_analyses: Mapped[dict | None] = mapped_column(postgresql.JSONB(none_as_null=True))
    # JSON serialized form of a BalanceCheck. May be null if the experiment type doesn't support
    # balance checks.
    balance_check: Mapped[dict | None] = mapped_column(postgresql.JSONB(none_as_null=True))
    power: Mapped[float | None] = mapped_column()
    alpha: Mapped[float | None] = mapped_column()
    fstat_thresh: Mapped[float | None] = mapped_column()
    desired_n: Mapped[int | None] = mapped_column()
    desired_n_clusters: Mapped[int | None] = mapped_column()

    # Experiment Registry
    impact: Mapped[str] = mapped_column(server_default="")
    decision: Mapped[str] = mapped_column(server_default="")

    __table_args__ = (CheckConstraint("end_date >= start_date", name="ck_experiments_end_not_before_start"),)

    # ArmAssignment table has many rows and is subject to bulk data operations;
    # for efficiency, we do not have a database-enforced ForeignKey constraint. This
    # explicit join description allows deletes to cascade to ArmAssignment when
    # an experiment is deleted.
    arm_assignments: Mapped[list[ArmAssignment]] = relationship(
        cascade="all, delete-orphan",
        lazy="raise",
        primaryjoin="Experiment.id == ArmAssignment.experiment_id",
        foreign_keys="ArmAssignment.experiment_id",
    )
    arms: Mapped[list[Arm]] = relationship(
        back_populates="experiment",
        order_by="asc(Arm.position)",
        cascade="all, delete-orphan",
    )
    datasource: Mapped[Datasource] = relationship(back_populates="experiments")
    webhooks: Mapped[list[Webhook]] = relationship(secondary="experiment_webhooks", back_populates="experiments")
    draws: Mapped[list[Draw]] = relationship(
        "Draw",
        back_populates="experiment",
        cascade="all, delete-orphan",
    )
    contexts: Mapped[list[Context]] = relationship(back_populates="experiment", cascade="all, delete-orphan")
    experiment_fields: Mapped[list[ExperimentField]] = relationship(
        back_populates="experiment",
        cascade="all, delete-orphan",
    )
    # All edits to experiment_filters should be done through experiment_fields.
    experiment_filters: Mapped[list[ExperimentFilter]] = relationship(
        back_populates="experiment",
        viewonly=True,
        overlaps="experiment_field,experiment_filters",
    )
    snapshots: Mapped[Snapshot] = relationship(viewonly=True)

    # Only one configuration per experiment allowd
    turn_config: Mapped[ExperimentTurnConfig | None] = relationship(
        back_populates="experiment", cascade="all, delete-orphan", uselist=False
    )

    def unique_id_field(self) -> ExperimentField | None:
        return next((f for f in self.experiment_fields if f.is_unique_id), None)

    def cluster_key_field(self) -> ExperimentField | None:
        return next((f for f in self.experiment_fields if f.is_cluster_key), None)


class Arm(Base):
    """Representation of arms of an experiment."""

    __tablename__ = "arms"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=arm_id_factory)
    name: Mapped[str] = mapped_column(String(255))
    description: Mapped[str] = mapped_column(String(2000))
    # 'position' records the insertion order of the arm in the original design spec,
    # starting at 1. By convention, 1 represents the baseline/control arm.
    position: Mapped[int | None] = mapped_column()
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id", ondelete="CASCADE"))
    organization_id: Mapped[str] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"))
    created_at: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())
    updated_at: Mapped[datetime] = mapped_column(
        server_default=sqlalchemy.sql.func.now(), onupdate=sqlalchemy.sql.func.now()
    )

    # Optional weight for unequal arm allocation. Weight must be in (0, 100) and all arm weights must sum to 100.
    arm_weight: Mapped[float | None] = mapped_column(Float)

    # Prior variables
    mu_init: Mapped[float | None] = mapped_column()
    sigma_init: Mapped[float | None] = mapped_column()
    mu: Mapped[list[float] | None] = mapped_column(ARRAY(Float))
    covariance: Mapped[list[list[float]] | None] = mapped_column(ARRAY(Float))

    alpha_init: Mapped[float | None] = mapped_column()
    beta_init: Mapped[float | None] = mapped_column()
    alpha: Mapped[float | None] = mapped_column()
    beta: Mapped[float | None] = mapped_column()

    organization: Mapped[Organization] = relationship(back_populates="arms")
    experiment: Mapped[Experiment] = relationship(back_populates="arms")
    draws: Mapped[list[Draw]] = relationship(
        "Draw",
        back_populates="arm",
        cascade="all, delete-orphan",
    )
    stats: Mapped[ArmStats | None] = relationship(uselist=False, lazy="raise", viewonly=True)


class ArmStats(Base):
    """Denormalized per-arm counters, maintained by insert/delete paths to avoid expensive scans on ArmAssignments."""

    __tablename__ = "arm_stats"

    arm_id: Mapped[str] = mapped_column(ForeignKey("arms.id", ondelete="CASCADE"), primary_key=True)
    population: Mapped[int] = mapped_column(server_default="0")
    # Cluster count present only for preassigned cluster-randomized experiments (set on bulk inserts).
    cluster_count: Mapped[int | None] = mapped_column(nullable=True, server_default=None)


class Draw(Base):
    """
    Base model for draws.
    """

    __tablename__ = "draws"

    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id", ondelete="CASCADE"), primary_key=True)
    participant_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    arm_id: Mapped[str] = mapped_column(ForeignKey("arms.id", ondelete="CASCADE"))
    created_at: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())

    # Observation data: these fields are set when an outcome is observed for this draw
    # after arm parameters are updated.
    observed_at: Mapped[datetime | None] = mapped_column()
    outcome: Mapped[float | None] = mapped_column()
    autofailed_outcome: Mapped[bool | None] = mapped_column()
    # When an arm update folded this draw's outcome into the arm's parameters.
    # NULL until then, so each update reads only the outcomes recorded since the previous one.
    applied_at: Mapped[datetime | None] = mapped_column()
    # Context values are assumed to be sorted by the experiment's corresponding context ids in ascending order.
    context_vals: Mapped[list[float] | None] = mapped_column(ARRAY(Float))
    current_mu: Mapped[list[float] | None] = mapped_column(ARRAY(Float))
    current_covariance: Mapped[list[list[float]] | None] = mapped_column(ARRAY(Float))
    current_alpha: Mapped[float | None] = mapped_column()
    current_beta: Mapped[float | None] = mapped_column()

    arm: Mapped[Arm] = relationship("Arm", back_populates="draws", lazy="joined")
    experiment: Mapped[Experiment] = relationship("Experiment", back_populates="draws", lazy="joined")
    __table_args__ = (
        # Each arm's resolved draws, newest outcome first. An arm update reads these to check whether any of the arm's
        # outcomes have been applied yet; once updates are running, the newest resolved draw usually answers that.
        Index(
            "ix_draws_resolved",
            arm_id,
            observed_at.desc(),
            postgresql_where=sqlalchemy.text("outcome IS NOT NULL"),
        ),
        # Outcomes for each arm that have not yet been applied in an arm update.
        # Each update reads them and marks them as applied
        Index(
            "ix_draws_unapplied",
            arm_id,
            postgresql_where=sqlalchemy.text("outcome IS NOT NULL AND applied_at IS NULL"),
        ),
        # The worker's view of an experiment's draws without outcomes, oldest first: autofail reads their deadlines
        # and DWH pulls read which ones to fill, without reading the resolved draws.
        Index("ix_draws_pending", experiment_id, created_at, postgresql_where=sqlalchemy.text("outcome IS NULL")),
        CheckConstraint(
            "(outcome IS NULL) = (autofailed_outcome IS NULL)",
            name="ck_draws_outcome_autofailed_paired",
        ),
    )


class Context(Base):
    """
    ORM for managing context for an experiment
    """

    __tablename__ = "context"

    id: Mapped[str] = mapped_column(primary_key=True, default=context_id_factory)
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(255))
    description: Mapped[str] = mapped_column(String(2000))
    value_type: Mapped[str] = mapped_column()

    experiment: Mapped[Experiment] = relationship("Experiment", back_populates="contexts")


class ExperimentField(Base):
    """Stores individual fields used in an experiment's design specification.

    Each row represents a table column used for one or more purposes (filter, metric, stratum, or
    unique_id). If a field is used for filtering, one should also join on the ExperimentFilter table
    to get the filter criteria.
    """

    __tablename__ = "experiment_fields"

    experiment_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("experiments.id", ondelete="CASCADE"), primary_key=True
    )
    field_name: Mapped[str] = mapped_column(String(255), primary_key=True)
    # Stores the enum value of the field's common_enums.DataType.
    data_type: Mapped[str] = mapped_column(String(50))

    # Unique ID metadata:
    # is_unique_id is true when this field is used as the experiment's unique ID.
    is_unique_id: Mapped[bool] = mapped_column(server_default=sqlalchemy.sql.false())
    # Cluster key metadata:
    # is_cluster_key is true when this field is used as the cluster identifier for
    # cluster-randomized experiments.
    is_cluster_key: Mapped[bool] = mapped_column(server_default=sqlalchemy.sql.false())
    # Strata metadata
    is_strata: Mapped[bool] = mapped_column(server_default=sqlalchemy.sql.false())
    # Metrics metadata:
    # metric_pct_change or metric_target will be set if this field is a metric,
    # whereas is_primary_metric is true only for the primary metric in the design spec.
    is_primary_metric: Mapped[bool] = mapped_column(server_default=sqlalchemy.sql.false())
    metric_pct_change: Mapped[float | None] = mapped_column(Float)
    metric_target: Mapped[float | None] = mapped_column(Float)
    # True when the experiment was created in one-time mode for this (primary) metric, i.e. only participants
    # with a null value for it were assigned.
    use_one_time_metric: Mapped[bool] = mapped_column(server_default=sqlalchemy.sql.false())
    # Bandit target metadata:
    # is_target is true when this field is the DWH-backed outcome column that a bandit (e.g. MAB-DWH)
    # optimises. The stored data_type is used to validate each outcome, pushed or pulled.
    is_target: Mapped[bool] = mapped_column(server_default=sqlalchemy.sql.false())
    # Filters metadata: not here, but determined by joining with ExperimentFilter

    experiment: Mapped[Experiment] = relationship(back_populates="experiment_fields")
    experiment_filters: Mapped[list[ExperimentFilter]] = relationship(
        back_populates="experiment_field",
        order_by="asc(ExperimentFilter.position)",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class ExperimentFilter(Base):
    """Stores individual filters used in an experiment's design specification."""

    __tablename__ = "experiment_filters"

    id: Mapped[str] = mapped_column(primary_key=True, default=experiment_filter_id_factory)
    # The position of the filter in the design spec, starting at 1.
    position: Mapped[int] = mapped_column()
    experiment_id: Mapped[str] = mapped_column(String(36), ForeignKey("experiments.id", ondelete="CASCADE"))
    field_name: Mapped[str] = mapped_column(String(255))
    relation: Mapped[str] = mapped_column(String(20))
    string_values: Mapped[list[str | None] | None] = mapped_column(ARRAY(String(255)))
    # We're ok with storing all numeric types as NUMERIC since it can hold any length up to the impl
    # limits, and we're not doing any indexing or aggregation of these values.
    numeric_values: Mapped[list[Decimal | None] | None] = mapped_column(ARRAY(Numeric))
    boolean_values: Mapped[list[bool | None] | None] = mapped_column(ARRAY(Boolean))

    experiment: Mapped[Experiment] = relationship(
        back_populates="experiment_filters",
        overlaps="experiment_filters",
    )
    experiment_field: Mapped[ExperimentField] = relationship(
        back_populates="experiment_filters",
        overlaps="experiment",
        order_by="asc(ExperimentFilter.position)",
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["experiment_id", "field_name"],
            ["experiment_fields.experiment_id", "experiment_fields.field_name"],
            ondelete="CASCADE",
        ),
        Index(
            "idx_experiment_filters_experiment_id_field_name",
            "experiment_id",
            "field_name",
        ),
    )


class Snapshot(Base):
    """Snapshots of experiment data."""

    __tablename__ = "snapshots"
    __table_args__ = (CheckConstraint("status IN ('success', 'failed')", name="ck_snapshots_status"),)

    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id", ondelete="CASCADE"), primary_key=True)
    id: Mapped[str] = mapped_column(primary_key=True, default=snapshot_id_factory, unique=True)
    created_at: Mapped[datetime] = mapped_column(server_default=sqlalchemy.sql.func.now())
    updated_at: Mapped[datetime] = mapped_column(
        server_default=sqlalchemy.sql.func.now(), onupdate=sqlalchemy.sql.func.now()
    )
    status: Mapped[SnapshotStatus] = mapped_column()
    # An optional informative message about the state of this task (for example, if a snapshot fails, it might contain
    # an informative error message).
    message: Mapped[str | None] = mapped_column()
    # JSON serialized form of an ExperimentAnalysisResponse. May be null if the snapshot is not yet a success.
    data: Mapped[dict | None] = mapped_column(postgresql.JSONB(none_as_null=True))

    experiment: Mapped[Experiment] = relationship(back_populates="snapshots", viewonly=True)


class JobStatus(Base):
    """The most recent outcomes and backoff of one worker job for one experiment.

    There is at most one row for each (experiment_id, job_name) pair. It is created when the job is first run for
    that experiment and updated in place after each later run. Only workers update these rows.
    """

    __tablename__ = "job_statuses"

    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id", ondelete="CASCADE"), primary_key=True)
    # Corresponds to Job.name.
    job_name: Mapped[str] = mapped_column(String(32), primary_key=True)
    # When the attempt that last ran this job started; attempts that run no job leave it unchanged.
    last_run_at: Mapped[datetime | None] = mapped_column()
    # When the job last successfully completed. This may be different from last_run_at if there was an error.
    last_success_at: Mapped[datetime | None] = mapped_column()
    # Crashes roll back the attempt along with its effects; only recorded failures count here.
    consecutive_failures: Mapped[int] = mapped_column(server_default="0")
    # The Python exception type and message from the last failed run, or the explicit error text the job returned.
    # Cleared when the job succeeds.
    last_error: Mapped[str | None] = mapped_column(String(2048))
    # The earliest time the job may run again. After a failure, this is the run's finish time plus the job's backoff
    # delay for its consecutive_failures; after a deferred run, it is the finish time plus the run's retry_after;
    # after a success, NULL.
    retry_not_before: Mapped[datetime | None] = mapped_column()
