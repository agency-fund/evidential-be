import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from xngin.apiserver import flags, routes
from xngin.apiserver.main import app
from xngin.apiserver.openapi import custom_openapi, humane_operation_id


def test_redoc_is_disabled():
    assert TestClient(app).get("/redoc").status_code == 404


def test_swagger_ui_is_served_in_development():
    response = TestClient(app).get(routes.LOCAL_SWAGGER_UI_PATH)
    assert response.status_code == 200
    assert "swagger-ui" in response.text


@pytest.mark.parametrize(
    ("hosted_docs_url", "path", "expected_status", "expected_location"),
    [
        ("", "/", 307, routes.LOCAL_SWAGGER_UI_PATH),
        ("", routes.LOCAL_SWAGGER_UI_PATH, 200, None),
        ("https://docs.example/api/", "/", 307, "https://docs.example/api/"),
        ("https://docs.example/api/", routes.LOCAL_SWAGGER_UI_PATH, 307, "https://docs.example/api/"),
    ],
)
def test_docs_redirects(
    monkeypatch: pytest.MonkeyPatch,
    hosted_docs_url: str,
    path: str,
    expected_status: int,
    expected_location: str | None,
):
    monkeypatch.setattr(flags, "XNGIN_HOSTED_DOCS_URL", hosted_docs_url)
    _docs_target, doc_paths_to_redirect = routes.hosted_docs_redirect_url()
    test_app = FastAPI(
        docs_url=None if routes.LOCAL_SWAGGER_UI_PATH in doc_paths_to_redirect else routes.LOCAL_SWAGGER_UI_PATH,
        redoc_url=None,
        generate_unique_id_function=humane_operation_id,
    )
    routes.register(test_app)

    response = TestClient(test_app).get(path, follow_redirects=False)
    assert response.status_code == expected_status
    if expected_location is None:
        assert "swagger-ui" in response.text
    else:
        assert response.headers["location"] == expected_location

    schema = custom_openapi(test_app)
    assert path not in schema["paths"]
