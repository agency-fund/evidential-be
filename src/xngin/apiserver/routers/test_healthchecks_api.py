import pytest

from xngin.apiserver.dependencies import xngin_sync_db_session
from xngin.apiserver.main import app
from xngin.apiserver.routers import healthchecks_api


def test_db_healthcheck(client):
    response = client.get("/_healthchecks/db")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_deadlock_answers_409_and_leaves_the_database_usable(client):
    for _ in range(2):
        response = client.get("/_healthchecks/deadlock")
        assert response.status_code == 409
        assert response.json() == {
            "message": "The request conflicted with a concurrent transaction and was rolled back."
        }
    assert client.get("/_healthchecks/db").status_code == 200


def test_deadlock_does_not_exist_outside_dev_environments(client, monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    assert client.get("/_healthchecks/deadlock").status_code == 404


@pytest.mark.parametrize("environment", [None, "", "production"])
def test_deadlock_takes_no_database_connection_outside_dev_environments(client, monkeypatch, environment):
    if environment is None:
        monkeypatch.delenv("ENVIRONMENT")
    else:
        monkeypatch.setenv("ENVIRONMENT", environment)

    def no_session():
        raise AssertionError("The deadlock healthcheck must not open a database session outside dev.")

    monkeypatch.setitem(app.dependency_overrides, xngin_sync_db_session, no_session)
    assert client.get("/_healthchecks/deadlock").status_code == 404


def test_deadlock_admits_one_request_at_a_time(client, monkeypatch):
    def no_session():
        raise AssertionError("A refused deadlock healthcheck must not open a database session.")

    with healthchecks_api._DEADLOCK_IN_FLIGHT:
        monkeypatch.setitem(app.dependency_overrides, xngin_sync_db_session, no_session)
        assert client.get("/_healthchecks/deadlock").status_code == 429
