"""The SSE stream takes its JWT as ?token=; the access log must not keep it."""

import logging

from serving.security import TokenQueryRedactor, install_access_log_redaction

JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJVU1JfMDAxIn0.c2lnbmF0dXJl"


def _access_record(path: str) -> logging.LogRecord:
    # uvicorn's access logger passes the path as an argument, not in the message.
    return logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:5000", "GET", f"/api/v2/documents/DOC_001/events?{path}", "1.1", 200),
        None,
    )


def test_token_value_is_masked_in_the_formatted_line():
    record = _access_record(f"token={JWT}")

    assert TokenQueryRedactor().filter(record) is True
    line = record.getMessage()

    assert JWT not in line
    assert "events?token=*** HTTP/1.1" in line


def test_other_query_params_survive():
    record = _access_record(f"since=5&token={JWT}&x=1")

    TokenQueryRedactor().filter(record)

    assert "events?since=5&token=***&x=1 " in record.getMessage()


def test_a_line_without_token_is_untouched():
    record = _access_record("page=2")

    TokenQueryRedactor().filter(record)

    assert record.args[2] == "/api/v2/documents/DOC_001/events?page=2"


def test_install_is_idempotent_on_the_uvicorn_access_logger():
    access = logging.getLogger("uvicorn.access")
    before = list(access.filters)
    try:
        install_access_log_redaction()
        install_access_log_redaction()
        assert sum(isinstance(f, TokenQueryRedactor) for f in access.filters) == 1
    finally:
        access.filters[:] = before


def test_the_app_installs_it():
    import serving.workflow_api  # noqa: F401

    access = logging.getLogger("uvicorn.access")
    assert any(isinstance(f, TokenQueryRedactor) for f in access.filters)
