"""Tests for the feedback endpoints in admin_api.py.

All tests interact with the system exclusively through the AdminAPIClient. No direct database access.
"""

import pytest

from xngin.apiserver.routers.admin.admin_api_types import (
    AddMemberToOrganizationRequest,
    CreateFeedbackRequest,
    CreateOrganizationRequest,
    FeedbackSummary,
    UpdateFeedbackRequest,
)
from xngin.apiserver.routers.auth.auth_dependencies import UNPRIVILEGED_EMAIL, UNPRIVILEGED_EMAIL_2
from xngin.apiserver.routers.common_enums import FeedbackTag, FeedbackVisibility
from xngin.apiserver.testing.admin_api_client import AdminAPIClient
from xngin.apiserver.testing.assertions import expect_status_code


def _make_shared_org(owner: AdminAPIClient, name: str) -> str:
    """Creates an organization whose members are both unprivileged test users. The privileged user is not a member."""
    org_id = owner.create_organizations(body=CreateOrganizationRequest(name=name)).data.id
    owner.add_member_to_organization(
        organization_id=org_id, body=AddMemberToOrganizationRequest(email=UNPRIVILEGED_EMAIL_2)
    )
    return org_id


def _create_feedback(
    client: AdminAPIClient,
    org_id: str,
    *,
    text: str = "The power calculation page is confusing.",
    visibility: FeedbackVisibility = FeedbackVisibility.PRIVATE,
    signed: bool = True,
) -> FeedbackSummary:
    return client.create_feedback(
        organization_id=org_id,
        body=CreateFeedbackRequest(text=text, visibility=visibility, signed=signed),
    ).data


def _only_item(client: AdminAPIClient, org_id: str) -> FeedbackSummary:
    items = client.list_organization_feedback(organization_id=org_id).data.items
    assert len(items) == 1
    return items[0]


def test_feedback_lifecycle_as_author(aclient_unpriv: AdminAPIClient):
    org_id = aclient_unpriv.create_organizations(body=CreateOrganizationRequest(name="feedback-lifecycle")).data.id

    created = aclient_unpriv.create_feedback(
        organization_id=org_id,
        body=CreateFeedbackRequest(
            text="  How do I add a metric?  ",
            tags=[FeedbackTag.HELP, FeedbackTag.EXPERIMENT_DESIGN, FeedbackTag.HELP],
        ),
    ).data
    assert created.text == "How do I add a metric?"
    assert created.tags == [FeedbackTag.HELP, FeedbackTag.EXPERIMENT_DESIGN]
    assert created.visibility == FeedbackVisibility.PRIVATE
    assert created.signed is True
    assert created.author_email == UNPRIVILEGED_EMAIL
    assert created.author_deleted is False
    assert created.organization_name == "feedback-lifecycle"
    assert created.resolved is False
    assert created.resolved_at is None
    assert created.is_mine is True
    assert created.can_edit and created.can_delete and created.can_resolve and created.can_change_privacy

    listed = _only_item(aclient_unpriv, org_id)
    assert listed == created

    aclient_unpriv.update_feedback(
        organization_id=org_id,
        feedback_id=created.id,
        body=UpdateFeedbackRequest(
            text="How do I add a ratio metric?",
            tags=[FeedbackTag.BUG],
            visibility=FeedbackVisibility.PUBLIC_EDIT,
            signed=False,
        ),
    )
    updated = _only_item(aclient_unpriv, org_id)
    assert updated.text == "How do I add a ratio metric?"
    assert updated.tags == [FeedbackTag.BUG]
    assert updated.visibility == FeedbackVisibility.PUBLIC_EDIT
    assert updated.signed is False
    assert updated.author_email is None
    assert updated.is_mine is True

    # Resolving sets resolved_at; resolving again keeps the original time; unresolving clears it.
    aclient_unpriv.update_feedback(
        organization_id=org_id, feedback_id=created.id, body=UpdateFeedbackRequest(resolved=True)
    )
    resolved = _only_item(aclient_unpriv, org_id)
    assert resolved.resolved is True
    assert resolved.resolved_at is not None
    aclient_unpriv.update_feedback(
        organization_id=org_id, feedback_id=created.id, body=UpdateFeedbackRequest(resolved=True)
    )
    assert _only_item(aclient_unpriv, org_id).resolved_at == resolved.resolved_at
    aclient_unpriv.update_feedback(
        organization_id=org_id, feedback_id=created.id, body=UpdateFeedbackRequest(resolved=False)
    )
    unresolved = _only_item(aclient_unpriv, org_id)
    assert unresolved.resolved is False
    assert unresolved.resolved_at is None

    aclient_unpriv.delete_feedback(organization_id=org_id, feedback_id=created.id)
    assert aclient_unpriv.list_organization_feedback(organization_id=org_id).data.items == []
    with expect_status_code(404):
        aclient_unpriv.delete_feedback(organization_id=org_id, feedback_id=created.id)
    aclient_unpriv.delete_feedback(organization_id=org_id, feedback_id=created.id, allow_missing=True)
    with expect_status_code(404):
        aclient_unpriv.update_feedback(
            organization_id=org_id, feedback_id=created.id, body=UpdateFeedbackRequest(text="gone")
        )


@pytest.mark.parametrize(
    ("visibility", "member_can_view", "member_can_edit"),
    [
        (FeedbackVisibility.PRIVATE, False, False),
        (FeedbackVisibility.PUBLIC_VIEW, True, False),
        (FeedbackVisibility.PUBLIC_EDIT, True, True),
    ],
)
def test_feedback_permissions_by_visibility(
    aclient: AdminAPIClient,
    aclient_unpriv: AdminAPIClient,
    aclient_unpriv_2: AdminAPIClient,
    visibility: FeedbackVisibility,
    member_can_view: bool,
    member_can_edit: bool,
):
    org_id = _make_shared_org(aclient_unpriv, f"feedback-perms-{visibility}")
    fb = _create_feedback(aclient_unpriv, org_id, visibility=visibility)

    # Another member of the organization.
    member_items = aclient_unpriv_2.list_organization_feedback(organization_id=org_id).data.items
    if not member_can_view:
        assert member_items == []
        with expect_status_code(404):
            aclient_unpriv_2.update_feedback(
                organization_id=org_id, feedback_id=fb.id, body=UpdateFeedbackRequest(text="x")
            )
        with expect_status_code(404):
            aclient_unpriv_2.delete_feedback(organization_id=org_id, feedback_id=fb.id)
    else:
        [item] = member_items
        assert item.is_mine is False
        assert item.author_email == UNPRIVILEGED_EMAIL
        assert item.can_edit is member_can_edit
        assert item.can_delete is member_can_edit
        assert item.can_resolve is False
        assert item.can_change_privacy is False
        with expect_status_code(403):
            aclient_unpriv_2.update_feedback(
                organization_id=org_id, feedback_id=fb.id, body=UpdateFeedbackRequest(resolved=True)
            )
        with expect_status_code(403):
            aclient_unpriv_2.update_feedback(
                organization_id=org_id,
                feedback_id=fb.id,
                body=UpdateFeedbackRequest(visibility=FeedbackVisibility.PRIVATE),
            )
        if member_can_edit:
            aclient_unpriv_2.update_feedback(
                organization_id=org_id,
                feedback_id=fb.id,
                body=UpdateFeedbackRequest(text="Edited by a teammate", tags=[FeedbackTag.OTHER]),
            )
            assert _only_item(aclient_unpriv, org_id).text == "Edited by a teammate"
        else:
            with expect_status_code(403):
                aclient_unpriv_2.update_feedback(
                    organization_id=org_id, feedback_id=fb.id, body=UpdateFeedbackRequest(text="x")
                )
            with expect_status_code(403):
                aclient_unpriv_2.delete_feedback(organization_id=org_id, feedback_id=fb.id)

    # A privileged user who is not a member may see, edit and resolve anything, but not change privacy.
    admin_item = _only_item(aclient, org_id)
    assert admin_item.is_mine is False
    assert admin_item.can_edit and admin_item.can_delete and admin_item.can_resolve
    assert admin_item.can_change_privacy is False
    aclient.update_feedback(
        organization_id=org_id,
        feedback_id=fb.id,
        body=UpdateFeedbackRequest(text="Edited by Evidential", resolved=True),
    )
    after_admin_edit = _only_item(aclient_unpriv, org_id)
    assert after_admin_edit.text == "Edited by Evidential"
    assert after_admin_edit.resolved is True
    with expect_status_code(403):
        aclient.update_feedback(
            organization_id=org_id,
            feedback_id=fb.id,
            body=UpdateFeedbackRequest(visibility=FeedbackVisibility.PUBLIC_EDIT),
        )
    with expect_status_code(403):
        aclient.update_feedback(organization_id=org_id, feedback_id=fb.id, body=UpdateFeedbackRequest(signed=False))

    deleter = aclient_unpriv_2 if member_can_edit else aclient
    deleter.delete_feedback(organization_id=org_id, feedback_id=fb.id)
    assert aclient_unpriv.list_organization_feedback(organization_id=org_id).data.items == []


def test_unsigned_feedback_hides_author_from_everyone(
    aclient: AdminAPIClient, aclient_unpriv: AdminAPIClient, aclient_unpriv_2: AdminAPIClient
):
    org_id = _make_shared_org(aclient_unpriv, "feedback-unsigned")
    fb = _create_feedback(aclient_unpriv, org_id, visibility=FeedbackVisibility.PUBLIC_VIEW, signed=False)
    assert fb.author_email is None
    assert fb.is_mine is True

    for client in (aclient, aclient_unpriv_2):
        item = _only_item(client, org_id)
        assert item.author_email is None
        assert item.author_deleted is False
        assert item.is_mine is False


def test_feedback_is_scoped_to_organization_members(aclient_unpriv: AdminAPIClient, aclient_unpriv_2: AdminAPIClient):
    org_id = aclient_unpriv.create_organizations(body=CreateOrganizationRequest(name="feedback-private-org")).data.id
    fb = _create_feedback(aclient_unpriv, org_id, visibility=FeedbackVisibility.PUBLIC_EDIT)
    other_org_id = aclient_unpriv_2.create_organizations(body=CreateOrganizationRequest(name="feedback-other")).data.id

    # A non-member cannot reach the organization at all.
    with expect_status_code(404):
        aclient_unpriv_2.list_organization_feedback(organization_id=org_id)
    with expect_status_code(404):
        _create_feedback(aclient_unpriv_2, org_id)
    with expect_status_code(404):
        aclient_unpriv_2.update_feedback(
            organization_id=org_id, feedback_id=fb.id, body=UpdateFeedbackRequest(text="x")
        )

    # Nor can they reach the feedback through an organization they do belong to.
    with expect_status_code(404):
        aclient_unpriv_2.update_feedback(
            organization_id=other_org_id, feedback_id=fb.id, body=UpdateFeedbackRequest(text="x")
        )
    with expect_status_code(404):
        aclient_unpriv_2.delete_feedback(organization_id=other_org_id, feedback_id=fb.id)
    assert _only_item(aclient_unpriv, org_id).text == fb.text


def test_list_all_feedback_is_privileged_only(
    aclient: AdminAPIClient, aclient_unpriv: AdminAPIClient, aclient_unpriv_2: AdminAPIClient
):
    with expect_status_code(403):
        aclient_unpriv.list_all_feedback()

    org_a = aclient_unpriv.create_organizations(body=CreateOrganizationRequest(name="feedback-all-a")).data.id
    org_b = aclient_unpriv_2.create_organizations(body=CreateOrganizationRequest(name="feedback-all-b")).data.id
    fb_a = _create_feedback(aclient_unpriv, org_a)
    fb_b = _create_feedback(aclient_unpriv_2, org_b)
    aclient.update_feedback(organization_id=org_b, feedback_id=fb_b.id, body=UpdateFeedbackRequest(resolved=True))

    items = aclient.list_all_feedback().data.items
    assert {(i.id, i.organization_name) for i in items} == {(fb_a.id, "feedback-all-a"), (fb_b.id, "feedback-all-b")}
    assert [i.id for i in aclient.list_all_feedback(resolved=False).data.items] == [fb_a.id]
    assert [i.id for i in aclient.list_all_feedback(resolved=True).data.items] == [fb_b.id]


def test_list_feedback_filters_and_paginates_newest_first(aclient_unpriv: AdminAPIClient):
    org_id = aclient_unpriv.create_organizations(body=CreateOrganizationRequest(name="feedback-pages")).data.id
    created = [_create_feedback(aclient_unpriv, org_id, text=f"feedback {i}") for i in range(3)]
    aclient_unpriv.update_feedback(
        organization_id=org_id, feedback_id=created[0].id, body=UpdateFeedbackRequest(resolved=True)
    )

    unresolved = aclient_unpriv.list_organization_feedback(organization_id=org_id, resolved=False).data.items
    assert {i.id for i in unresolved} == {created[1].id, created[2].id}
    resolved = aclient_unpriv.list_organization_feedback(organization_id=org_id, resolved=True).data.items
    assert [i.id for i in resolved] == [created[0].id]

    page_1 = aclient_unpriv.list_organization_feedback(organization_id=org_id, page_size=2).data
    assert len(page_1.items) == 2
    assert page_1.next_page_token
    page_2 = aclient_unpriv.list_organization_feedback(
        organization_id=org_id, page_size=2, page_token=page_1.next_page_token
    ).data
    assert len(page_2.items) == 1
    assert page_2.next_page_token == ""
    all_items = page_1.items + page_2.items
    assert {i.id for i in all_items} == {fb.id for fb in created}
    timestamps = [i.created_at for i in all_items]
    assert timestamps == sorted(timestamps, reverse=True)


@pytest.mark.parametrize(
    "body",
    [
        {"text": ""},
        {"text": "   "},
        {"text": "x" * 5001},
        {"text": "ok", "tags": ["not_a_tag"]},
        {"text": "ok", "tags": ["bug"] * 11},
        {"text": "ok", "visibility": "everyone"},
        {"text": "ok", "unknown_field": True},
    ],
)
def test_create_feedback_validation(aclient_unpriv: AdminAPIClient, body: dict):
    org_id = aclient_unpriv.create_organizations(body=CreateOrganizationRequest(name="feedback-validation")).data.id
    # Post raw JSON because the typed client cannot serialize invalid values.
    response = aclient_unpriv.client.post(f"/v1/m/organizations/{org_id}/feedback", json=body)
    assert response.status_code == 422, response.text


def test_feedback_is_kept_when_its_author_is_deleted(
    aclient: AdminAPIClient, aclient_unpriv: AdminAPIClient, aclient_unpriv_2: AdminAPIClient
):
    org_id = _make_shared_org(aclient_unpriv, "feedback-deleted-author")
    signed = _create_feedback(aclient_unpriv_2, org_id, text="signed", visibility=FeedbackVisibility.PUBLIC_VIEW)
    unsigned = _create_feedback(
        aclient_unpriv_2, org_id, text="unsigned", visibility=FeedbackVisibility.PUBLIC_VIEW, signed=False
    )

    author_id = next(u.id for u in aclient.list_users().data.items if u.email == UNPRIVILEGED_EMAIL_2)
    aclient.delete_user(user_id=author_id)

    by_id = {i.id: i for i in aclient_unpriv.list_organization_feedback(organization_id=org_id).data.items}
    assert by_id[signed.id].author_email is None
    assert by_id[signed.id].author_deleted is True
    assert by_id[signed.id].is_mine is False
    assert by_id[unsigned.id].author_deleted is False
    # With the author gone, only privileged users may still remove it.
    assert by_id[signed.id].can_delete is False
    aclient.delete_feedback(organization_id=org_id, feedback_id=signed.id)
