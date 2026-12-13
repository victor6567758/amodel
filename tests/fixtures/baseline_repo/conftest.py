"""Shared fixtures plus the acceptance-criteria (AC) tracking plugin.

Tests link themselves to a criterion with  @pytest.mark.ac("AC-1").
After the run we write ac_results.json, which scripts/check_ac_coverage.py reads.
The same file is used by the agent locally and by GitHub Actions.
"""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.store import store

_ac_results: dict[str, list[str]] = {}


def pytest_configure(config):
    config.addinivalue_line("markers", "ac(id): link a test to an acceptance criterion, e.g. AC-1")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    # Record the "call" phase, or a setup phase that did not pass (error/skip).
    if report.when == "call" or (report.when == "setup" and not report.passed):
        for marker in item.iter_markers("ac"):
            _ac_results.setdefault(marker.args[0], []).append(report.outcome)


def pytest_sessionfinish(session, exitstatus):
    Path("ac_results.json").write_text(json.dumps(_ac_results, indent=2))


@pytest.fixture(autouse=True)
def _clean_store():
    store.reset()
    yield
    store.reset()


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)
