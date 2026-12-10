"""Extraction outlives a broken deploy window.

3 attempts at 1 and 2 minutes meant a deploy broken for over ~3 minutes failed
extraction for good (DOC_017–019). The run activity resumes from stored pages, so
a late retry is cheap. ImportError stays retryable on purpose: a half-deployed tree
is the transient failure this backoff is for.
"""

from datetime import timedelta

from workflows.extraction_workflow import EXTRACTION_RUN_RETRY


def _total_backoff(policy) -> timedelta:
    total, interval = timedelta(0), policy.initial_interval
    for _ in range(policy.maximum_attempts - 1):
        total += min(interval, policy.maximum_interval)
        interval = interval * policy.backoff_coefficient
    return total


def test_backoff_spans_a_long_deploy_window():
    policy = EXTRACTION_RUN_RETRY
    assert policy.initial_interval == timedelta(seconds=30)
    assert policy.backoff_coefficient == 2.0
    assert policy.maximum_interval == timedelta(minutes=10)
    assert policy.maximum_attempts >= 6
    assert _total_backoff(policy) >= timedelta(minutes=15)


def test_only_data_dependent_failures_are_final():
    assert EXTRACTION_RUN_RETRY.non_retryable_error_types == ["DegenerateOcrError"]
