"""Swagger stays off in production unless DOCUFLOW_API_DOCS turns it back on.

DOCUFLOW_PROD also pins uvicorn without --reload and enforces a real JWT secret,
so a developer who needs /docs must not have to switch production mode off.
"""

import pytest

from serving.workflow_api import _api_docs_enabled


@pytest.mark.parametrize(
    "env, enabled",
    [
        ({}, True),
        ({"DOCUFLOW_PROD": "1"}, False),
        ({"DOCUFLOW_PROD": "1", "DOCUFLOW_API_DOCS": "1"}, True),
        ({"DOCUFLOW_PROD": "true", "DOCUFLOW_API_DOCS": "0"}, False),
        ({"DOCUFLOW_PROD": "0", "DOCUFLOW_API_DOCS": "0"}, True),
    ],
)
def test_docs_switch(env, enabled):
    assert _api_docs_enabled(env) is enabled
