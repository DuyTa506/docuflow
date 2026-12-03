"""Every header the bundled FE sends must pass a CORS preflight.

Fe-Library's interceptor adds ``ngrok-skip-browser-warning`` to every request. The
same-origin build never preflights, but ``ng serve`` on localhost:4200 through an SSH
tunnel does, and the unlisted header turned every call into a 400 (2026-12-03).
"""

from serving.workflow_api import CORS_ALLOW_HEADERS


def test_the_fe_interceptor_headers_are_allowed():
    allowed = {h.lower() for h in CORS_ALLOW_HEADERS}
    assert {"authorization", "content-type", "ngrok-skip-browser-warning"} <= allowed
