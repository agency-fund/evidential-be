"""Transaction-neutral outcome batches shared by maintenance jobs."""

from collections.abc import Iterable
from dataclasses import dataclass

from loguru import logger
from sqlalchemy import ColumnElement, and_
from sqlalchemy.orm import InstrumentedAttribute, Session

from xngin.apiserver.exceptions_common import LateValidationError
from xngin.apiserver.routers.experiments.experiments_common import (
    record_bandit_outcome_impl,
    update_bandit_arm_outcome_stats_impl,
)
from xngin.apiserver.sqla import tables


def is_pending_draw(experiment_id: str | InstrumentedAttribute[str]) -> ColumnElement[bool]:
    """Match the experiment's draws that have no outcome yet."""
    return and_(tables.Draw.experiment_id == experiment_id, tables.Draw.outcome.is_(None))


@dataclass(slots=True, frozen=True)
class Outcome:
    participant_id: str
    # None means no value is available yet, so the draw stays unresolved.
    value: float | None
    autofailed: bool = False


@dataclass(slots=True)
class OutcomeReport:
    # Count of successfully applied outcome updates
    ingested: int = 0
    # The value was incompatible for this experiment type, or some other failure.
    invalid: int = 0
    # Not in the warehouse yet, or the target column is still NULL. The draw keeps
    # outcome=NULL and is re-read on a later run.
    pending: int = 0


def apply_outcomes(
    session: Session,
    experiment: tables.Experiment,
    outcomes: Iterable[Outcome],
    *,
    skip_invalid: bool = False,
) -> OutcomeReport:
    """Record a batch of outcomes on their draws without committing. Arms are updated later by BanditUpdateJob.

    Outcomes without a value are counted as pending and left unresolved. Validation errors precede writes in the
    updater. Only warehouse ingestion may skip them; all other failures roll back through the caller's transaction
    boundary.
    """
    report = OutcomeReport()
    for outcome in outcomes:
        if outcome.value is None:
            report.pending += 1
            continue
        with logger.contextualize(participant_id=outcome.participant_id):
            try:
                arm_id, context_vals = record_bandit_outcome_impl(
                    xngin_session=session,
                    experiment=experiment,
                    participant_id=outcome.participant_id,
                    outcome=outcome.value,
                    autofailed_outcome=outcome.autofailed,
                )
                update_bandit_arm_outcome_stats_impl(
                    xngin_session=session,
                    arm_id=arm_id,
                    outcome=outcome.value,
                    context_vals=context_vals,
                )
            except LateValidationError as exc:
                if not skip_invalid:
                    raise
                logger.info(f"Skipping invalid warehouse outcome: {exc}")
                report.invalid += 1
            else:
                report.ingested += 1
    return report
