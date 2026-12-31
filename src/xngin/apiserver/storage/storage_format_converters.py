"""Converts between API and jsonb storage models used by our internal database models.

To better decouple the API from the storage models, this file defines helpers to set/get JSONB
columns of their respective SQLALchemy models, and construct API types from SQLA/jsonb storage
types. Our SQLA tables ideally shouldn't depend on xngin/apiserver/*; but for those that declare
JSONB type columns for multi-value/complex types, use the converters to get/set them properly.
"""

import operator
from datetime import datetime
from typing import Any, Self, assert_never

import numpy as np
from pydantic import TypeAdapter

from xngin.apiserver.routers import common_api_types as capi
from xngin.apiserver.routers.common_enums import (
    DataType,
    DataTypeStorageClass,
    ExperimentState,
    ExperimentsType,
    StopAssignmentReason,
)
from xngin.apiserver.settings import GoogleSheetsDsn
from xngin.apiserver.sqla import tables
from xngin.stats.bandit_weights_to_prior import (
    convert_arm_weights_to_prior_params,
)


def _upsert_field_used(
    field_name: str,
    field_type_map: dict[str, DataType],
    fields_used_map: dict[str, tables.ExperimentField],
    **field_kwargs: Any,
) -> tables.ExperimentField:
    """
    Helper function for adding or updating ExperimentField objects to associate with an experiment.

    Args:
        field_name - the name of an underlying table column used in the experiment
        field_type_map - used to resolve the data type of the field_name
        fields_used_map - in-out map used to store ExperimentField objects by field_name
        field_kwargs - additional fields to set on the ExperimentField object
    """
    field = fields_used_map.get(field_name)
    if field is not None:
        for key, value in field_kwargs.items():
            setattr(field, key, value)
        return field

    resolved_type = field_type_map.get(field_name, DataType.UNKNOWN)
    field = tables.ExperimentField(
        field_name=field_name,
        data_type=resolved_type.value,
        experiment_filters=[],
        **field_kwargs,
    )
    fields_used_map[field_name] = field
    return field


def _experiment_filter_from_spec_filter(
    field_type_map: dict[str, DataType],
    spec_filter: capi.Filter,
    index: int,
) -> tables.ExperimentFilter:
    """Convert a DesignSpec's Filter object into a tables.ExperimentFilter."""
    values = spec_filter.value
    datatype = field_type_map.get(spec_filter.field_name, DataType.UNKNOWN)
    match datatype.storage_class():
        case DataTypeStorageClass.BOOLEAN:
            values = [None if v is None else bool(v) for v in values]
            return tables.ExperimentFilter(
                position=index + 1,
                relation=spec_filter.relation,
                boolean_values=values,
            )
        case DataTypeStorageClass.NUMERIC:
            return tables.ExperimentFilter(
                position=index + 1,
                relation=spec_filter.relation,
                numeric_values=values,
            )
        case _:
            values = [None if v is None else str(v) for v in values]
            return tables.ExperimentFilter(
                position=index + 1,
                relation=spec_filter.relation,
                string_values=values,
            )


def _make_freq_experiment_fields(
    design_spec: capi.BaseFrequentistDesignSpec,
    field_type_map: dict[str, DataType],
) -> list[tables.ExperimentField]:
    """Make ExperimentField objects for a frequentist experiment."""
    #  Each key is a field name used in the spec and will map to a final ExperimentField object.
    fields_used_map: dict[str, tables.ExperimentField] = {}

    _upsert_field_used(design_spec.primary_key, field_type_map, fields_used_map, is_unique_id=True)

    if isinstance(design_spec, capi.PreassignedFrequentistExperimentSpec) and design_spec.cluster_key:
        _upsert_field_used(design_spec.cluster_key, field_type_map, fields_used_map, is_cluster_key=True)

    # Add filters. Fields used as filters technically could be reused with different filter values.
    for idx, spec_filter in enumerate(design_spec.filters):
        filter_field = _upsert_field_used(spec_filter.field_name, field_type_map, fields_used_map)
        filter_field.experiment_filters.append(_experiment_filter_from_spec_filter(field_type_map, spec_filter, idx))

    # Add metrics
    if design_spec.metrics:
        for index, metric in enumerate(design_spec.metrics):
            metric_field = _upsert_field_used(metric.field_name, field_type_map, fields_used_map)
            if index == 0:
                metric_field.is_primary_metric = True
            metric_field.metric_pct_change = metric.metric_pct_change
            metric_field.metric_target = metric.metric_target
            metric_field.use_one_time_metric = metric.use_one_time_metric

    # Add strata
    if design_spec.strata:
        for stratum in design_spec.strata:
            _upsert_field_used(stratum.field_name, field_type_map, fields_used_map, is_strata=True)

    # Finally convert the fields_used_map to a list usable as an Experiment's experiment_fields
    return list(fields_used_map.values())


def _make_mab_dwh_experiment_fields(
    design_spec: capi.MABDwhExperimentSpec,
    field_type_map: dict[str, DataType],
) -> list[tables.ExperimentField]:
    """Make the primary_key and target ExperimentField objects for a MAB-DWH experiment."""
    fields_used_map: dict[str, tables.ExperimentField] = {}
    _upsert_field_used(design_spec.primary_key, field_type_map, fields_used_map, is_unique_id=True)
    _upsert_field_used(design_spec.target_field_name, field_type_map, fields_used_map, is_target=True)
    return list(fields_used_map.values())


def _make_experiment_fields_from_design_spec(
    design_spec: capi.DesignSpec,
    field_type_map: dict[str, DataType] | None = None,
) -> list[tables.ExperimentField]:
    """Make ExperimentField objects for a DesignSpec."""
    field_type_map = field_type_map or {}
    match design_spec:
        case capi.MABExperimentSpec() | capi.CMABExperimentSpec():
            return []
        case capi.MABDwhExperimentSpec():
            return _make_mab_dwh_experiment_fields(design_spec, field_type_map)
        case capi.PreassignedFrequentistExperimentSpec() | capi.OnlineFrequentistExperimentSpec():
            return _make_freq_experiment_fields(design_spec, field_type_map)
        case _:
            assert_never(design_spec)


class ExperimentStorageConverter:
    """Converts API components to storage components and vice versa for an Experiment."""

    def __init__(self, experiment: tables.Experiment):
        """
        Assemble a partial experiment with setters, and get the final object or derived API objects.
        """
        self.experiment = experiment

    def get_experiment(self) -> tables.Experiment:
        """When you're done assembling the experiment, use this to get the final object."""
        return self.experiment

    def _convert_experiment_field_to_api_filters(
        self,
        experiment_field: tables.ExperimentField,
    ) -> list[tuple[int, capi.Filter]]:
        """Converts an ExperimentField to a list of (position, API filter) tuples, or empty list if not a filter."""
        filters = []
        for f in experiment_field.experiment_filters:
            # Convert storage type to API type
            values: list[Any]
            if experiment_field.data_type == DataType.BIGINT:
                values = [None if v is None else str(v) for v in (f.numeric_values or [])]
            elif experiment_field.data_type == DataType.INTEGER:
                # NUMERIC loads as Decimal, which Filter would coerce to float.
                values = [None if v is None else int(v) for v in (f.numeric_values or [])]
            else:
                values = f.string_values or f.numeric_values or f.boolean_values or []
            filters.append((
                f.position,
                capi.Filter(
                    field_name=experiment_field.field_name,
                    relation=capi.Relation(f.relation),
                    value=values,
                ),
            ))

        return filters

    def _convert_experiment_field_to_api_metric(
        self,
        experiment_field: tables.ExperimentField,
    ) -> capi.DesignSpecMetricRequest | None:
        """Converts an ExperimentField to an API metric, or None if the field is not a metric."""
        if (
            experiment_field.is_primary_metric
            or experiment_field.metric_pct_change is not None
            or experiment_field.metric_target is not None
        ):
            return capi.DesignSpecMetricRequest(
                field_name=experiment_field.field_name,
                metric_pct_change=experiment_field.metric_pct_change,
                metric_target=experiment_field.metric_target,
                use_one_time_metric=experiment_field.use_one_time_metric,
            )
        return None

    def _convert_experiment_field_to_api_stratum(
        self,
        experiment_field: tables.ExperimentField,
    ) -> capi.Stratum | None:
        """Converts an ExperimentField to an API stratum, or None if the field is not a stratum."""
        if experiment_field.is_strata:
            return capi.Stratum(field_name=experiment_field.field_name)
        return None

    def get_design_spec_filters(self) -> list[capi.Filter]:
        """Return design-spec filters from experiment_fields sorted by their position."""
        position_filters: list[tuple[int, capi.Filter]] = []
        for ef in self.experiment.experiment_fields:
            if api_filters := self._convert_experiment_field_to_api_filters(ef):
                position_filters.extend(api_filters)

        return [f[1] for f in sorted(position_filters, key=operator.itemgetter(0))]

    def get_design_spec_metrics(self) -> list[capi.DesignSpecMetricRequest]:
        """Return design-spec metrics from experiment_fields, with the primary metric first."""
        metrics = []
        # experiment_fields has no defined order, but the design spec treats metrics[0] as the primary metric
        # (e.g. one-time mode is only valid there), so put it first. sorted() is stable for the rest.
        for ef in sorted(self.experiment.experiment_fields, key=lambda f: not f.is_primary_metric):
            if api_metric := self._convert_experiment_field_to_api_metric(ef):
                metrics.append(api_metric)
        return metrics

    def get_design_spec_strata(self) -> list[capi.Stratum]:
        """Return design-spec strata from experiment_fields."""
        strata = []
        for ef in self.experiment.experiment_fields:
            if api_stratum := self._convert_experiment_field_to_api_stratum(ef):
                strata.append(api_stratum)
        return strata

    def get_field_type_map(self) -> dict[str, DataType]:
        """Return a map of all the field names used in the experiment to their respective data types."""
        return {ef.field_name: DataType(ef.data_type) for ef in self.experiment.experiment_fields}

    def get_design_spec(self) -> capi.DesignSpec:
        """Converts stored experiment metadata to a DesignSpec object."""
        base_experiment_dict = {
            "experiment_type": self.experiment.experiment_type,
            "experiment_name": self.experiment.name,
            "description": self.experiment.description,
            "design_url": self.experiment.design_url or None,
            "start_date": self.experiment.start_date,
            "end_date": self.experiment.end_date,
        }
        if self.experiment.experiment_type in {
            ExperimentsType.FREQ_ONLINE.value,
            ExperimentsType.FREQ_PREASSIGNED.value,
        }:
            primary_key_field = self.experiment.unique_id_field()
            if self.experiment.datasource_table is None or primary_key_field is None:
                raise ValueError(
                    f"Frequentist experiment {self.experiment.id} "
                    "is missing datasource_table or unique participant key field."
                )
            freq_spec_dict: dict[str, object] = {
                **base_experiment_dict,
                "table_name": self.experiment.datasource_table,
                "primary_key": primary_key_field.field_name,
                "arms": [
                    {
                        "arm_id": arm.id,
                        "arm_name": arm.name,
                        "arm_description": arm.description,
                        "arm_weight": arm.arm_weight,
                    }
                    for arm in self.experiment.arms
                ],
                "strata": self.get_design_spec_strata(),
                "metrics": self.get_design_spec_metrics(),
                "filters": self.get_design_spec_filters(),
                "power": self.experiment.power,
                "alpha": self.experiment.alpha,
                "fstat_thresh": self.experiment.fstat_thresh,
                "desired_n": self.experiment.desired_n,
            }
            if self.experiment.experiment_type == ExperimentsType.FREQ_PREASSIGNED.value:
                cluster_key_field = self.experiment.cluster_key_field()
                freq_spec_dict["cluster_key"] = cluster_key_field.field_name if cluster_key_field else None
                freq_spec_dict["desired_n_clusters"] = self.experiment.desired_n_clusters

            return TypeAdapter(capi.DesignSpec).validate_python(freq_spec_dict)

        if self.experiment.experiment_type in {
            ExperimentsType.MAB_ONLINE.value,
            ExperimentsType.MAB_ONLINE_DWH.value,
            ExperimentsType.CMAB_ONLINE.value,
        }:
            if not self.experiment.prior_type or not self.experiment.reward_type:
                raise ValueError(f"Bandit experiment {self.experiment.id} must have prior_type and reward_type set.")
            contexts = None
            if self.experiment.experiment_type == ExperimentsType.CMAB_ONLINE.value:
                contexts = [
                    capi.Context(
                        context_id=context.id,
                        context_name=context.name,
                        context_description=context.description,
                        value_type=capi.ContextType(context.value_type),
                    )
                    for context in self.experiment.contexts
                ]

            mab_dwh_fields: dict[str, Any] = {}
            if self.experiment.experiment_type == ExperimentsType.MAB_ONLINE_DWH.value:
                primary_key_field = self.experiment.unique_id_field()
                target_field = next(f for f in self.experiment.experiment_fields if f.is_target)
                if self.experiment.datasource_table is None or primary_key_field is None:
                    raise ValueError(
                        f"MAB-DWH experiment {self.experiment.id} "
                        "is missing datasource_table or unique participant key field."
                    )
                mab_dwh_fields = {
                    "table_name": self.experiment.datasource_table,
                    "primary_key": primary_key_field.field_name,
                    "target_field_name": target_field.field_name,
                }

            return TypeAdapter(capi.DesignSpec).validate_python({
                **base_experiment_dict,
                **mab_dwh_fields,
                "arms": [
                    {
                        "arm_id": arm.id,
                        "arm_name": arm.name,
                        "arm_description": arm.description,
                        "arm_weight": arm.arm_weight,
                        "mu_init": arm.mu_init,
                        "sigma_init": arm.sigma_init,
                        "alpha_init": arm.alpha_init,
                        "beta_init": arm.beta_init,
                        "mu": arm.mu,
                        "covariance": arm.covariance,
                        "alpha": arm.alpha,
                        "beta": arm.beta,
                    }
                    for arm in self.experiment.arms
                ],
                "prior_type": capi.PriorTypes(self.experiment.prior_type),
                "reward_type": capi.LikelihoodTypes(self.experiment.reward_type),
                "enable_autofail": self.experiment.enable_autofail,
                "autofail_window": self.experiment.autofail_window,
                "autofail_outcome_value": self.experiment.autofail_outcome_value,
                "update_frequency_hours": self.experiment.update_frequency_hours,
                "contexts": contexts,
            })
        raise ValueError(f"Unsupported experiment type: {self.experiment.experiment_type}")

    def get_balance_check(self) -> capi.BalanceCheck | None:
        if self.experiment.balance_check is not None:
            return capi.BalanceCheck.model_validate(self.experiment.balance_check)
        return None

    def get_power_response(
        self,
    ) -> capi.PowerResponse | None:
        if self.experiment.power_analyses is None:
            return None
        return capi.PowerResponse.model_validate(self.experiment.power_analyses)

    def get_spreadsheet_full_url(self) -> str | None:
        """Full URL of a committed spreadsheet experiment's outcomes tab; None for anything else."""
        if self.experiment.state != ExperimentState.COMMITTED or self.experiment.datasource_table is None:
            return None
        # Check the stored driver first: get_config() would decrypt other datasources' credentials.
        dwh_config = self.experiment.datasource.config["dwh"]
        if dwh_config["driver"] != "google_sheets":
            return None
        spreadsheet_id = GoogleSheetsDsn.model_validate(dwh_config).get_spreadsheet_id()
        return f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}/edit#gid={self.experiment.datasource_table}"

    def get_experiment_config(
        self,
        assign_summary: capi.AssignSummary,
        webhook_ids: list[str] | None = None,
    ) -> capi.GetExperimentResponse:
        """Construct an ExperimentConfig from the internal Experiment and an AssignSummary.

        Expects assign_summary since that typically requires a db lookup."""
        return capi.GetExperimentResponse(
            experiment_id=self.experiment.id,
            datasource_id=self.experiment.datasource_id,
            spreadsheet_full_url=self.get_spreadsheet_full_url(),
            state=ExperimentState(self.experiment.state),
            stopped_assignments_at=self.experiment.stopped_assignments_at,
            stopped_assignments_reason=StopAssignmentReason.from_str(self.experiment.stopped_assignments_reason),
            design_spec=self.get_design_spec(),
            power_analyses=self.get_power_response(),
            assign_summary=assign_summary,
            webhooks=webhook_ids or [],
            decision=self.experiment.decision,
            impact=self.experiment.impact,
        )

    def get_experiment_response(
        self,
        assign_summary: capi.AssignSummary,
        webhook_ids: list[str] | None = None,
    ) -> capi.GetExperimentResponse:
        # Although GetExperimentResponse is a subclass of ExperimentConfig, we revalidate the
        # response in case we ever change the API.
        return capi.GetExperimentResponse.model_validate(
            self.get_experiment_config(assign_summary, webhook_ids).model_dump()
        )

    def get_create_experiment_response(
        self,
        assign_summary: capi.AssignSummary,
        webhook_ids: list[str] | None = None,
    ) -> capi.CreateExperimentResponse:
        # Revalidate the response in case we ever change the API.
        return capi.CreateExperimentResponse.model_validate(
            self.get_experiment_config(assign_summary, webhook_ids).model_dump()
        )

    @classmethod
    def init_from_components(
        cls,
        datasource_id: str,
        organization_id: str,
        design_spec: capi.DesignSpec,
        state: ExperimentState = ExperimentState.ASSIGNED,
        stopped_assignments_at: datetime | None = None,
        stopped_assignments_reason: StopAssignmentReason | str | None = None,
        balance_check: capi.BalanceCheck | None = None,
        power_analyses: capi.PowerResponse | None = None,
        n_trials: int = 0,
        decision: str = "",
        impact: str = "",
        field_type_map: dict[str, DataType] | None = None,
    ) -> Self:
        """Init experiment with arms from components. Get the final object with get_experiment()."""
        # Initialize common fields
        experiment = tables.Experiment(
            datasource_id=datasource_id,
            experiment_type=design_spec.experiment_type,
            datasource_table=None,
            name=design_spec.experiment_name,
            description=design_spec.description,
            design_url=str(design_spec.design_url) if design_spec.design_url else None,
            state=state.value,
            start_date=design_spec.start_date,
            end_date=design_spec.end_date,
            stopped_assignments_at=stopped_assignments_at,
            stopped_assignments_reason=stopped_assignments_reason,
            decision=decision,
            impact=impact,
        )

        match design_spec:
            case capi.PreassignedFrequentistExperimentSpec() | capi.OnlineFrequentistExperimentSpec():
                # Set frequentist-specific fields
                experiment.datasource_table = design_spec.table_name
                experiment.power = design_spec.power
                experiment.alpha = design_spec.alpha
                experiment.fstat_thresh = design_spec.fstat_thresh
                experiment.desired_n = design_spec.desired_n
                if isinstance(design_spec, capi.PreassignedFrequentistExperimentSpec):
                    experiment.desired_n_clusters = design_spec.desired_n_clusters

                experiment.arms = [
                    tables.Arm(
                        name=arm.arm_name,
                        description=arm.arm_description or "",
                        arm_weight=arm.arm_weight,
                        position=i,
                        experiment_id=experiment.id,
                        organization_id=organization_id,
                    )
                    for i, arm in enumerate(design_spec.arms, start=1)
                ]
                experiment.experiment_fields = _make_experiment_fields_from_design_spec(design_spec, field_type_map)
                experiment.balance_check = (
                    None if balance_check is None else capi.BalanceCheck.model_validate(balance_check).model_dump()
                )
                experiment.power_analyses = (
                    None if power_analyses is None else capi.PowerResponse.model_validate(power_analyses).model_dump()
                )
                return cls(experiment)

            case capi.MABExperimentSpec() | capi.MABDwhExperimentSpec() | capi.CMABExperimentSpec():
                if isinstance(design_spec, capi.CMABExperimentSpec) and not design_spec.contexts:
                    raise ValueError(f"CMAB experiment {experiment.id} must have contexts set.")

                if isinstance(design_spec, capi.MABDwhExperimentSpec):
                    experiment.datasource_table = design_spec.table_name
                    experiment.experiment_fields = _make_experiment_fields_from_design_spec(design_spec, field_type_map)

                # Set bandit fields
                context_len = len(design_spec.contexts) if design_spec.contexts else 1
                if design_spec.contexts:
                    experiment.contexts = [
                        tables.Context(
                            name=context.context_name,
                            description=context.context_description or "",
                            value_type=context.value_type.value,
                            experiment_id=experiment.id,
                        )
                        for context in design_spec.contexts
                    ]
                experiment.reward_type = design_spec.reward_type.value
                experiment.prior_type = design_spec.prior_type.value
                experiment.n_trials = n_trials
                experiment.enable_autofail = design_spec.enable_autofail
                experiment.autofail_window = design_spec.autofail_window
                experiment.autofail_outcome_value = design_spec.autofail_outcome_value
                experiment.update_frequency_hours = design_spec.update_frequency_hours

                arm_weights = design_spec.get_validated_arm_weights()
                if arm_weights:
                    param1, param2 = convert_arm_weights_to_prior_params(
                        arm_weights=arm_weights, prior_type=design_spec.prior_type
                    )
                    match design_spec.prior_type:
                        case capi.PriorTypes.BETA:
                            for arm, alpha, beta in zip(design_spec.arms, param1, param2, strict=True):
                                arm.alpha_init = alpha
                                arm.beta_init = beta
                        case capi.PriorTypes.NORMAL:
                            for arm, mu, sigma in zip(design_spec.arms, param1, param2, strict=True):
                                arm.mu_init = mu
                                arm.sigma_init = sigma

                experiment.arms = [
                    tables.Arm(
                        name=arm.arm_name,
                        description=arm.arm_description or "",
                        arm_weight=arm.arm_weight,
                        position=i,
                        experiment_id=experiment.id,
                        organization_id=organization_id,
                        mu_init=arm.mu_init,
                        sigma_init=arm.sigma_init,
                        mu=None if arm.mu_init is None else [arm.mu_init] * context_len,
                        covariance=None
                        if arm.sigma_init is None
                        else np.diag([arm.sigma_init**2] * context_len).tolist(),
                        alpha_init=arm.alpha_init,
                        beta_init=arm.beta_init,
                        alpha=arm.alpha_init,
                        beta=arm.beta_init,
                    )
                    for i, arm in enumerate(design_spec.arms, start=1)
                ]

                return cls(experiment)
            case _:
                assert_never(design_spec)


def to_arm_bandit(arm: tables.Arm) -> capi.ArmBandit:
    """Convert a stored arm to its API representation."""
    return capi.ArmBandit(
        arm_id=arm.id,
        arm_name=arm.name,
        arm_description=arm.description,
        alpha_init=arm.alpha_init,
        beta_init=arm.beta_init,
        alpha=arm.alpha,
        beta=arm.beta,
        mu_init=arm.mu_init,
        sigma_init=arm.sigma_init,
        mu=arm.mu,
        covariance=arm.covariance,
    )
