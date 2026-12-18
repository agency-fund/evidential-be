"""Tests of the validation of BigQuery service account credentials."""

import pytest

from xngin.apiserver.routers.common_api_types import validate_gcp_service_account_info_json


@pytest.mark.parametrize("content", ["[]", '["type", "project_id", "private_key_id", "private_key", "client_email"]'])
def test_service_account_json_must_be_an_object(content: str):
    with pytest.raises(ValueError, match="must be an object"):
        validate_gcp_service_account_info_json(content)
