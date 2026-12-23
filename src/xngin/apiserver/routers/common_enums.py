import decimal
import enum
from typing import Any, NamedTuple, Self

import numpy as np
import sqlalchemy.sql
from loguru import logger
from sqlalchemy.dialects.postgresql.json import JSON, JSONB


class ExperimentState(enum.StrEnum):
    """
    Experiment lifecycle states.

    Experiments are born in to the ASSIGNED state. The abandon_experiment and commit_experiment APIs transition them to
    the terminal ABANDONED or COMMITTED states, respectively.

    The name of the ASSIGNED state was chosen when we only supported freq-preassigned experiments. Today it represents
    an experiment in a draft state.
    """

    ASSIGNED = "assigned"
    ABANDONED = "abandoned"
    COMMITTED = "committed"


class StopAssignmentReason(enum.StrEnum):
    """The reason assignments were stopped."""

    @classmethod
    def from_str(cls, value: str | None) -> Self | None:
        """Create StopAssignmentReason from string. Returns None if value is None."""
        return None if value is None else cls(value)

    PREASSIGNED = "preassigned"  # preassigned experiments do not allow additional assignments
    END_DATE = "end_date"  # end date reached
    MANUAL = "manual"  # manually stopped by user
    TARGET_N = "target_n"  # target total number of participants across all arms reached


class DataType(enum.StrEnum):
    """Defines the supported data types for fields in the data source."""

    BOOLEAN = "boolean"
    CHARACTER_VARYING = "character varying"
    UUID = "uuid"
    DATE = "date"
    INTEGER = "integer"
    DOUBLE_PRECISION = "double precision"
    NUMERIC = "numeric"
    TIMESTAMP_WITHOUT_TIMEZONE = "timestamp without time zone"
    TIMESTAMP_WITH_TIMEZONE = "timestamp with time zone"
    BIGINT = "bigint"
    JSONB = "jsonb"
    JSON = "json"
    UNKNOWN = "unknown"
    # NOTE: If adding types, the frontend (e.g. data-type-badge.tsx when viewing participant type
    # details) should also be updated to badge appropriately in the UI.

    @classmethod
    def match(cls, value) -> DataType:
        """Maps a Python or SQLAlchemy type or value's type to the corresponding DataType.

        Value may be a Python type or a SQLAlchemy type.
        """
        if value in DataType:
            return DataType[value]
        if value is str:
            return DataType.CHARACTER_VARYING
        if isinstance(value, sqlalchemy.sql.sqltypes.Uuid):
            return DataType.UUID
        if isinstance(value, sqlalchemy.sql.sqltypes.String):
            return DataType.CHARACTER_VARYING
        if isinstance(value, sqlalchemy.sql.sqltypes.Boolean):
            return DataType.BOOLEAN
        if isinstance(value, sqlalchemy.sql.sqltypes.BigInteger):
            return DataType.BIGINT
        if isinstance(value, sqlalchemy.sql.sqltypes.Integer):
            return DataType.INTEGER
        if isinstance(value, sqlalchemy.sql.sqltypes.Double):
            return DataType.DOUBLE_PRECISION
        if isinstance(value, sqlalchemy.sql.sqltypes.Float):
            return DataType.DOUBLE_PRECISION
        if isinstance(value, sqlalchemy.sql.sqltypes.Numeric):
            return DataType.NUMERIC
        if isinstance(value, sqlalchemy.sql.sqltypes.Date):
            return DataType.DATE
        if isinstance(value, sqlalchemy.sql.sqltypes.DateTime) and value.timezone:
            return DataType.TIMESTAMP_WITH_TIMEZONE
        if isinstance(value, sqlalchemy.sql.sqltypes.DateTime) and not value.timezone:
            return DataType.TIMESTAMP_WITHOUT_TIMEZONE
        if isinstance(value, JSONB):
            return DataType.JSONB
        if isinstance(value, JSON):
            return DataType.JSON
        if value is int:
            return DataType.INTEGER
        if value is float:
            return DataType.DOUBLE_PRECISION
        logger.warning("Unmatched type: {}", type(value))
        return DataType.UNKNOWN

    @classmethod
    def supported_participant_id_types(cls) -> list[DataType]:
        """Returns the list of data types that are supported as participant IDs."""
        return [
            DataType.INTEGER,
            DataType.BIGINT,
            DataType.UUID,
            DataType.CHARACTER_VARYING,
        ]

    @classmethod
    def is_supported_type(cls, data_type: Self):
        """Returns True if the type is supported as a strata, filter, and/or metric."""
        return data_type not in {
            DataType.JSONB,
            DataType.JSON,
            DataType.UNKNOWN,
        }

    @classmethod
    def is_supported_metric_type(cls, data_type: Self) -> bool:
        """Returns True if the type may be used as a metric."""
        return data_type in {
            DataType.BOOLEAN,
            DataType.BIGINT,
            DataType.INTEGER,
            DataType.DOUBLE_PRECISION,
            DataType.NUMERIC,
        }

    def is_supported_as_metric(self) -> bool:
        """Returns True if the type may be used as a metric."""
        return DataType.is_supported_metric_type(self)

    def is_supported(self):
        """Returns True if the type is supported as a strata, filter, and/or metric."""
        return DataType.is_supported_type(self)

    def storage_class(self):
        """Returns the DataTypeStorageClass for this type.

        DataTypeStorageClass.NUMERIC covers INTEGER, DOUBLE PRECISION, NUMERIC, and BIGINT. They all
        use numeric_values (NUMERIC[]), which loads as Decimal. Those types still differ as API
        filter values; to convert back, see ExperimentStorageConverter.get_design_spec_filters().
        """
        match self:
            case (
                DataType.CHARACTER_VARYING
                | DataType.UUID
                | DataType.DATE
                | DataType.TIMESTAMP_WITHOUT_TIMEZONE
                | DataType.TIMESTAMP_WITH_TIMEZONE
            ):
                return DataTypeStorageClass.STRING
            case DataType.BOOLEAN:
                return DataTypeStorageClass.BOOLEAN
            case DataType.INTEGER | DataType.DOUBLE_PRECISION | DataType.NUMERIC | DataType.BIGINT:
                return DataTypeStorageClass.NUMERIC
            case _:
                raise RuntimeError(f"Unsupported data type {self}")

    @classmethod
    def is_numeric_type(cls, data_type: Self) -> bool:
        """Returns True if the type is numeric."""
        return data_type in {
            DataType.INTEGER,
            DataType.DOUBLE_PRECISION,
            DataType.NUMERIC,
            DataType.BIGINT,
        }


class NoSummaryReason(enum.StrEnum):
    """Why a field has no summary:

    - high_cardinality: the string field has too many distinct values to list.
    - unsupported_type: the field's data type has no summary.
    - timeout: computing the summary took too long.
    - too_large: computing the summary would scan more data than allowed.
    - empty: the table has no rows.
    - disabled: the datasource has not enabled field summaries.
    """

    HIGH_CARDINALITY = "high_cardinality"
    UNSUPPORTED_TYPE = "unsupported_type"
    TIMEOUT = "timeout"
    TOO_LARGE = "too_large"
    EMPTY = "empty"
    DISABLED = "disabled"


class DataTypeStorageClass(enum.StrEnum):
    """Which experiment_filters.*_values column stores a DataType value.

    STRING uses string_values, NUMERIC uses numeric_values, and BOOLEAN uses boolean_values.
    Several DataType values share one class; see DataType.storage_class().  See
    ExperimentStorageConverter.get_design_spec_filters() for how to convert back to API filters.
    """

    STRING = enum.auto()
    NUMERIC = enum.auto()
    BOOLEAN = enum.auto()


class Relation(enum.StrEnum):
    """Defines operators for filtering values.

    INCLUDES matches when the value matches any of the provided values, including null if explicitly
    specified. This is equivalent to NOT(EXCLUDES(values)).

    EXCLUDES matches when the value does not match any of the provided values, including null if
    explicitly specified. If null is not explicitly excluded, we include nulls in the result.

    BETWEEN matches when the value is between the two provided bounds (inclusive). Either bound can be
    null for an open-ended range. A null value matches only if a 3rd value of null is provided. BETWEEN
    applies to numeric, date and timestamp values.
    """

    INCLUDES = "includes"
    EXCLUDES = "excludes"
    BETWEEN = "between"


class MetricType(enum.StrEnum):
    """Classifies metrics by their value type."""

    BINARY = "binary"
    NUMERIC = "numeric"

    @classmethod
    def from_python_type(cls, python_type: type) -> MetricType:
        """Maps Python types to metric types."""

        if python_type in {int, float, decimal.Decimal}:
            return MetricType.NUMERIC
        if python_type is bool:
            return MetricType.BINARY
        raise ValueError(f"Unsupported type: {python_type}")


class MetricPowerAnalysisMessageType(enum.StrEnum):
    """Classifies metric power analysis results."""

    SUFFICIENT = "sufficient"
    INSUFFICIENT = "insufficient"
    NO_BASELINE = "no baseline"
    NO_AVAILABLE_N = "no available n"
    ZERO_EFFECT_SIZE = "zero effect size"
    ZERO_STDDEV = "zero variation"


class ExperimentsType(enum.StrEnum):
    """
    Enum for the experiment types.
    """

    MAB_ONLINE = "mab_online"
    MAB_ONLINE_DWH = "mab_online_dwh"
    CMAB_ONLINE = "cmab_online"
    FREQ_ONLINE = "freq_online"
    FREQ_PREASSIGNED = "freq_preassigned"

    def is_freq(self) -> bool:
        """Returns True if the experiment type is a frequentist experiment."""
        return self in {ExperimentsType.FREQ_ONLINE, ExperimentsType.FREQ_PREASSIGNED}

    def is_bandit(self) -> bool:
        """Returns True if the experiment type is a bandit experiment."""
        return self in {
            ExperimentsType.MAB_ONLINE,
            ExperimentsType.MAB_ONLINE_DWH,
            ExperimentsType.CMAB_ONLINE,
        }

    def is_cmab(self) -> bool:
        """Returns True if the experiment type is a CMAB experiment."""
        return self == ExperimentsType.CMAB_ONLINE


class PriorTypes(enum.StrEnum):
    """
    Enum for the prior distribution of the arm.
    """

    BETA = "beta"
    NORMAL = "normal"

    def __call__(self, theta: np.ndarray, **kwargs: Any) -> np.ndarray:
        """
        Return the log pdf of the input param.
        """
        if self == PriorTypes.BETA:
            alpha = kwargs.get("alpha", np.ones_like(theta))
            beta = kwargs.get("beta", np.ones_like(theta))
            pdf = (alpha - 1) * np.log(theta) + (beta - 1) * np.log(1 - theta)
            return np.array(pdf)

        if self == PriorTypes.NORMAL:
            mu = kwargs.get("mu", np.zeros_like(theta))
            covariance = kwargs.get("covariance", np.diag(np.ones_like(theta)))
            inv_cov = np.linalg.inv(covariance)
            x = theta - mu
            pdf = -0.5 * x @ inv_cov @ x
            return np.array(pdf)
        raise ValueError(f"Unsupported prior type: {self}.")


class UpdateTypeBeta(NamedTuple):
    """Update parameters for Beta prior distributions."""

    alpha: float
    beta: float


class UpdateTypeNormal(NamedTuple):
    """Update parameters for Normal prior distributions."""

    mu: list[float]
    covariance: list[list[float]]


# Union type for all prior updates
PriorUpdateType = UpdateTypeBeta | UpdateTypeNormal


class LikelihoodTypes(enum.StrEnum):
    """
    Enum for the likelihood distribution of the reward.
    """

    BERNOULLI = "binary"
    NORMAL = "real-valued"

    def __call__(self, reward: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """
        Calculate the log likelihood of the reward.

        Parameters
        ----------
        reward : The reward.
        probs : The probability of the reward.
        """
        if self == LikelihoodTypes.NORMAL:
            llhood = -0.5 * np.sum((reward - probs) ** 2)
            return np.array(llhood)
        if self == LikelihoodTypes.BERNOULLI:
            llhood = np.sum(reward * np.log(probs) + (1 - reward) * np.log(1 - probs))
            return np.array(llhood)
        raise ValueError(f"Unsupported likelihood type: {self}.")


class ContextType(enum.StrEnum):
    """
    Enum for the type of context.
    """

    BINARY = "binary"
    REAL_VALUED = "real-valued"


class ContextLinkFunctions(enum.StrEnum):
    """
    Enum for the link function of the arm params and context.
    """

    NONE = "none"
    LOGISTIC = "logistic"

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """
        Apply the link function to the input param.

        Parameters
        ----------
        x : The input param.
        """
        if self == ContextLinkFunctions.NONE:
            return x
        if self == ContextLinkFunctions.LOGISTIC:
            return np.array(1.0 / (1.0 + np.exp(-x)))
        raise ValueError(f"Unsupported link function: {self}.")


class ExperimentAnalysisType(enum.StrEnum):
    """Enum for the analysis types."""

    FREQ = "freq"
    BANDIT = "bandit"


class SignupMode(enum.StrEnum):
    """Who may sign in, and who gets a user account the first time they sign in.

    - `existing`: only existing users, including invited users, may sign in.
    - `existing_and_domains`: existing users may sign in, and a user account is created for anyone whose verified email
      address is at a domain whose domain settings have `allow_signup` set.
    - `anyone`: existing users may sign in, and a user account is created for anyone who signs in.
    """

    EXISTING = "existing"
    EXISTING_AND_DOMAINS = "existing_and_domains"
    ANYONE = "anyone"


class SnapshotStatus(enum.StrEnum):
    """Describes the status of a snapshot."""

    SUCCESS = "success"
    FAILED = "failed"


class FeedbackTag(enum.StrEnum):
    """The area of Evidential that a feedback item is about."""

    EXPERIMENT_DESIGN = "experiment_design"
    DATASOURCE_SETUP = "datasource_setup"
    EXPERIMENT_ANALYSIS = "experiment_analysis"
    ASSIGNMENTS = "assignments"
    INTEGRATIONS = "integrations"
    ORGANIZATION_SETTINGS = "organization_settings"
    BUG = "bug"
    FEATURE_REQUEST = "feature_request"
    HELP = "help"
    OTHER = "other"
