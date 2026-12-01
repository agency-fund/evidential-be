"""Who may see and change feedback, and conversion of feedback to API types."""

from dataclasses import dataclass

import sqlalchemy
from sqlalchemy import ColumnElement, or_

from xngin.apiserver.routers.admin.admin_api_types import FeedbackSummary
from xngin.apiserver.routers.common_enums import FeedbackTag, FeedbackVisibility
from xngin.apiserver.sqla import tables


@dataclass(frozen=True)
class FeedbackPermissions:
    can_view: bool
    can_edit: bool
    can_delete: bool
    can_resolve: bool
    can_change_privacy: bool


def feedback_permissions(user: tables.User, feedback: tables.Feedback) -> FeedbackPermissions:
    """Returns what the user may do with the feedback.

    Assumes the caller has already checked that the user may access the feedback's organization.
    """
    if feedback.user_id is not None and feedback.user_id == user.id:
        return FeedbackPermissions(
            can_view=True, can_edit=True, can_delete=True, can_resolve=True, can_change_privacy=True
        )
    # Privileged users may do anything except change privacy, so that they cannot reveal an unsigned author.
    if user.is_privileged:
        return FeedbackPermissions(
            can_view=True, can_edit=True, can_delete=True, can_resolve=True, can_change_privacy=False
        )
    visibility = FeedbackVisibility(feedback.visibility)
    is_public_edit = visibility == FeedbackVisibility.PUBLIC_EDIT
    return FeedbackPermissions(
        can_view=visibility != FeedbackVisibility.PRIVATE,
        can_edit=is_public_edit,
        can_delete=is_public_edit,
        can_resolve=False,
        can_change_privacy=False,
    )


def visible_feedback_filter(user: tables.User) -> ColumnElement[bool]:
    """Returns a WHERE condition matching the feedback the user may view. Must agree with feedback_permissions()."""
    if user.is_privileged:
        return sqlalchemy.true()
    return or_(
        tables.Feedback.visibility != FeedbackVisibility.PRIVATE.value,
        tables.Feedback.user_id == user.id,
    )


def convert_feedback_to_summary(user: tables.User, feedback: tables.Feedback) -> FeedbackSummary:
    """Converts feedback to the API type as seen by the given user.

    Reads feedback.user and feedback.organization, so preload them when converting many rows.
    """
    permissions = feedback_permissions(user, feedback)
    author = feedback.user if feedback.signed else None
    return FeedbackSummary(
        id=feedback.id,
        organization_id=feedback.organization_id,
        organization_name=feedback.organization.name,
        created_at=feedback.created_at,
        updated_at=feedback.updated_at,
        text=feedback.text,
        # Drop tags that are no longer FeedbackTag values, rather than failing to list the feedback.
        tags=[FeedbackTag(tag) for tag in feedback.tags if tag in FeedbackTag],
        visibility=FeedbackVisibility(feedback.visibility),
        signed=feedback.signed,
        resolved=feedback.resolved_at is not None,
        resolved_at=feedback.resolved_at,
        author_email=author.email if author is not None else None,
        author_deleted=feedback.signed and feedback.user_id is None,
        is_mine=feedback.user_id is not None and feedback.user_id == user.id,
        can_edit=permissions.can_edit,
        can_delete=permissions.can_delete,
        can_resolve=permissions.can_resolve,
        can_change_privacy=permissions.can_change_privacy,
    )
