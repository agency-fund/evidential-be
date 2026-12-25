"""Tests for the feedback endpoints in admin_api.py.

All tests interact with the system exclusively through the AdminAPIClient. No direct database access.
"""

import pytest

from xngin.apiserver import pagination
from xngin.apiserver.routers.admin.admin_api_types import (
    AddMemberToOrganizationRequest,
    CreateFeedbackRequest,
    CreateOrganizationRequest,
    FeedbackSummary,
    UpdateFeedbackRequest,
)
from xngin.apiserver.routers.auth.auth_dependencies import PRIVILEGED_EMAIL, UNPRIVILEGED_EMAIL, UNPRIVILEGED_EMAIL_2
from xngin.apiserver.routers.common_enums import FeedbackTag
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
    client: AdminAPIClient, org_id: str, *, text: str = "The power calculation page is confusing."
) -> FeedbackSummary:
    return client.create_feedback(
        organization_id=org_id,
        body=CreateFeedbackRequest(text=text),
    ).data


def _only_item(client: AdminAPIClient, org_id: str) -> FeedbackSummary:
    items = client.list_organization_feedback(organization_id=org_id).data.items
    assert len(items) == 1
    return items[0]


def test_member_can_send_but_not_read_resolve_or_delete(aclient_unpriv: AdminAPIClient):
    org_id = aclient_unpriv.create_organizations(body=CreateOrganizationRequest(name="feedback-member")).data.id

    created = aclient_unpriv.create_feedback(
        organization_id=org_id,
        body=CreateFeedbackRequest(
            text="  How do I add a metric?  ",
            tags=[FeedbackTag.HELP, FeedbackTag.EXPERIMENT_DESIGN, FeedbackTag.HELP],
        ),
    ).data
    assert created.text == "How do I add a metric?"
    # tags should be sorted alphabetically
    assert created.tags == [FeedbackTag.EXPERIMENT_DESIGN, FeedbackTag.HELP]
    assert created.author_email == UNPRIVILEGED_EMAIL
    assert created.author_deleted is False
    assert created.organization_name == "feedback-member"
    assert created.resolved is False
    assert created.resolved_at is None

    with expect_status_code(403):
        aclient_unpriv.list_organization_feedback(organization_id=org_id)
    with expect_status_code(403):
        aclient_unpriv.list_all_feedback()
    with expect_status_code(403):
        aclient_unpriv.update_feedback(
            organization_id=org_id, feedback_id=created.id, body=UpdateFeedbackRequest(resolved=True)
        )
    with expect_status_code(403):
        aclient_unpriv.delete_feedback(organization_id=org_id, feedback_id=created.id)
    with expect_status_code(403):
        aclient_unpriv.delete_feedback(organization_id=org_id, feedback_id=created.id, allow_missing=True)


def test_non_member_cannot_send_feedback(aclient_unpriv: AdminAPIClient, aclient_unpriv_2: AdminAPIClient):
    org_id = aclient_unpriv.create_organizations(body=CreateOrganizationRequest(name="feedback-private-org")).data.id
    with expect_status_code(404):
        _create_feedback(aclient_unpriv_2, org_id)


def test_privileged_lifecycle(aclient: AdminAPIClient, aclient_unpriv: AdminAPIClient):
    org_id = aclient_unpriv.create_organizations(body=CreateOrganizationRequest(name="feedback-lifecycle")).data.id
    created = _create_feedback(aclient_unpriv, org_id)

    # The privileged user is not a member of the organization but can still see its feedback.
    assert _only_item(aclient, org_id) == created

    # Resolving sets resolved_at; resolving again keeps the original time; unresolving clears it.
    aclient.update_feedback(organization_id=org_id, feedback_id=created.id, body=UpdateFeedbackRequest(resolved=True))
    resolved = _only_item(aclient, org_id)
    assert resolved.resolved is True
    assert resolved.resolved_at is not None
    aclient.update_feedback(organization_id=org_id, feedback_id=created.id, body=UpdateFeedbackRequest(resolved=True))
    assert _only_item(aclient, org_id).resolved_at == resolved.resolved_at
    aclient.update_feedback(organization_id=org_id, feedback_id=created.id, body=UpdateFeedbackRequest(resolved=False))
    unresolved = _only_item(aclient, org_id)
    assert unresolved.resolved is False
    assert unresolved.resolved_at is None

    aclient.delete_feedback(organization_id=org_id, feedback_id=created.id)
    assert aclient.list_organization_feedback(organization_id=org_id).data.items == []
    with expect_status_code(404):
        aclient.delete_feedback(organization_id=org_id, feedback_id=created.id)
    aclient.delete_feedback(organization_id=org_id, feedback_id=created.id, allow_missing=True)
    with expect_status_code(404):
        aclient.update_feedback(
            organization_id=org_id, feedback_id=created.id, body=UpdateFeedbackRequest(resolved=True)
        )


def test_privileged_cannot_reach_feedback_through_another_organization(
    aclient: AdminAPIClient, aclient_unpriv: AdminAPIClient
):
    org_id = aclient_unpriv.create_organizations(body=CreateOrganizationRequest(name="feedback-home")).data.id
    other_org_id = aclient_unpriv.create_organizations(body=CreateOrganizationRequest(name="feedback-other")).data.id
    fb = _create_feedback(aclient_unpriv, org_id)

    with expect_status_code(404):
        aclient.update_feedback(
            organization_id=other_org_id, feedback_id=fb.id, body=UpdateFeedbackRequest(resolved=True)
        )
    with expect_status_code(404):
        aclient.delete_feedback(organization_id=other_org_id, feedback_id=fb.id)
    assert aclient.list_organization_feedback(organization_id=other_org_id).data.items == []
    assert _only_item(aclient, org_id).id == fb.id


def test_list_all_feedback(aclient: AdminAPIClient, aclient_unpriv: AdminAPIClient, aclient_unpriv_2: AdminAPIClient):
    org_a = aclient_unpriv.create_organizations(body=CreateOrganizationRequest(name="feedback-all-a")).data.id
    org_b = aclient_unpriv_2.create_organizations(body=CreateOrganizationRequest(name="feedback-all-b")).data.id
    fb_a = _create_feedback(aclient_unpriv, org_a)
    fb_b = _create_feedback(aclient_unpriv_2, org_b)
    aclient.update_feedback(organization_id=org_b, feedback_id=fb_b.id, body=UpdateFeedbackRequest(resolved=True))

    items = aclient.list_all_feedback().data.items
    assert {(i.id, i.organization_name) for i in items} == {(fb_a.id, "feedback-all-a"), (fb_b.id, "feedback-all-b")}
    assert [i.id for i in aclient.list_all_feedback(resolved=False).data.items] == [fb_a.id]
    assert [i.id for i in aclient.list_all_feedback(resolved=True).data.items] == [fb_b.id]


def test_list_all_feedback_filters_by_organization_and_tag(
    aclient: AdminAPIClient, aclient_unpriv: AdminAPIClient, aclient_unpriv_2: AdminAPIClient
):
    org_a = aclient_unpriv.create_organizations(body=CreateOrganizationRequest(name="feedback-filter-a")).data.id
    org_b = aclient_unpriv_2.create_organizations(body=CreateOrganizationRequest(name="feedback-filter-b")).data.id
    a_bug = aclient_unpriv.create_feedback(
        organization_id=org_a, body=CreateFeedbackRequest(text="a bug", tags=[FeedbackTag.BUG])
    ).data
    a_help = aclient_unpriv.create_feedback(
        organization_id=org_a, body=CreateFeedbackRequest(text="a question", tags=[FeedbackTag.HELP])
    ).data
    b_bug = aclient_unpriv_2.create_feedback(
        organization_id=org_b,
        body=CreateFeedbackRequest(text="b bug", tags=[FeedbackTag.FEATURE_REQUEST, FeedbackTag.BUG]),
    ).data
    b_untagged = _create_feedback(aclient_unpriv_2, org_b, text="b untagged")

    by_org = aclient.list_all_feedback(organization_id=org_a).data.items
    assert {i.id for i in by_org} == {a_bug.id, a_help.id}
    by_tag = aclient.list_all_feedback(tag=FeedbackTag.BUG).data.items
    assert {i.id for i in by_tag} == {a_bug.id, b_bug.id}
    by_both = aclient.list_all_feedback(organization_id=org_a, tag=FeedbackTag.BUG).data.items
    assert [i.id for i in by_both] == [a_bug.id]
    assert aclient.list_all_feedback(organization_id=org_b, tag=FeedbackTag.HELP).data.items == []
    assert [i.id for i in aclient.list_all_feedback(untagged=True).data.items] == [b_untagged.id]
    assert aclient.list_all_feedback(organization_id=org_a, untagged=True).data.items == []

    # Request directly because the typed client cannot send a tag that is not a FeedbackTag.
    response = aclient.client.get("/v1/m/feedback", params={"tag": "not_a_tag"})
    assert response.status_code == 422, response.text

    # Request cannot send a tag and set untagged to true at the same time.
    response = aclient.client.get("/v1/m/feedback", params={"tag": "bug", "untagged": "true"})
    assert response.status_code == 422, response.text


def test_list_feedback_filters_and_paginates_newest_first(aclient: AdminAPIClient, aclient_unpriv: AdminAPIClient):
    org_id = aclient_unpriv.create_organizations(body=CreateOrganizationRequest(name="feedback-pages")).data.id
    created = [_create_feedback(aclient_unpriv, org_id, text=f"feedback {i}") for i in range(3)]
    aclient.update_feedback(
        organization_id=org_id, feedback_id=created[0].id, body=UpdateFeedbackRequest(resolved=True)
    )

    unresolved = aclient.list_organization_feedback(organization_id=org_id, resolved=False).data.items
    assert {i.id for i in unresolved} == {created[1].id, created[2].id}
    resolved = aclient.list_organization_feedback(organization_id=org_id, resolved=True).data.items
    assert [i.id for i in resolved] == [created[0].id]

    page_1 = aclient.list_organization_feedback(organization_id=org_id, page_size=2).data
    assert len(page_1.items) == 2
    assert page_1.next_page_token
    page_2 = aclient.list_organization_feedback(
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
    fb = _create_feedback(aclient_unpriv_2, org_id)

    author_id = next(u.id for u in aclient.list_users().data.items if u.email == UNPRIVILEGED_EMAIL_2)
    aclient.delete_user(user_id=author_id)

    kept = _only_item(aclient, org_id)
    assert kept.id == fb.id
    assert kept.author_email is None
    assert kept.author_deleted is True
    aclient.delete_feedback(organization_id=org_id, feedback_id=fb.id)


def test_list_feedback_binds_route_name_user_and_parameters(aclient: AdminAPIClient, monkeypatch: pytest.MonkeyPatch):
    """Pins what the pagination dependency binds page tokens to when a request goes through the app's routing."""
    caller_id = aclient.list_users(email_contains=PRIVILEGED_EMAIL).data.items[0].id
    org_id = aclient.create_organizations(body=CreateOrganizationRequest(name="feedback-binding")).data.id
    calls: list[tuple[str, str, dict[str, list[str]]]] = []
    original = pagination.page_token_context

    def spy(route_name, user_id, parameters):
        calls.append((route_name, user_id, dict(parameters)))
        return original(route_name, user_id, parameters)

    monkeypatch.setattr(pagination, "page_token_context", spy)

    response = aclient.client.get(
        f"/v1/m/organizations/{org_id}/feedback",
        params={"resolved": "false", "page_size": 5, "skip": 0, "_": "1"},
    )
    assert response.status_code == 200, response.text
    response = aclient.client.get("/v1/m/feedback", params=[("tag", "bug"), ("organization_id", org_id)])
    assert response.status_code == 200, response.text

    assert calls == [
        (
            "list_organization_feedback",
            caller_id,
            {"path:organization_id": [org_id], "query:resolved": ["false"]},
        ),
        (
            "list_all_feedback",
            caller_id,
            {"query:organization_id": [org_id], "query:tag": ["bug"]},
        ),
    ]
