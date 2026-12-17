"""pytest plugin: write every failed test id, and every failed collection with its traceback, to $MUT_OUT."""

import json
import os

_failed: dict[str, str] = {}
_collect: dict[str, str] = {}
_passed: set[str] = set()


def pytest_runtest_logreport(report):
    if report.failed:
        _failed.setdefault(report.nodeid, report.when)
    elif report.passed and report.when == 'call':
        _passed.add(report.nodeid)


def pytest_collectreport(report):
    if report.failed:
        _collect[report.nodeid] = str(report.longrepr)[-6000:]


def pytest_sessionfinish(session, exitstatus):
    with open(os.environ['MUT_OUT'], 'w') as f:
        json.dump({'failed': _failed, 'collect': _collect, 'passed': sorted(_passed), 'exit': int(exitstatus)}, f)
