"""The suite's fixtures and pytest hooks, and nothing a test imports.

A fixture here sets something up and takes it down, runs once per parameter,
or solves once for every test of a module. A model and its data are in
``tests.models``, and what tests share besides is in ``tests.helpers``.
Everything here is linopy-free and pandas-free at import, so it loads on a bare
install.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

import specsolve as sps
from specsolve._engine import routes
from specsolve._sinks import SOLVERS
from tests.helpers import PORT_REFERENCES, port_spec
from tests.models import (
    DISPATCH_SPEC,
    DISPATCH_YAML,
    EXPRESSION_READER_SPEC,
    dispatch_table_inputs,
    expression_reader_sources,
)

if TYPE_CHECKING:
    from specsolve.types import Sweep


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        '--update-golden',
        action='store_true',
        default=False,
        help='rewrite committed golden output (examples/*.out) from this run instead of asserting on it',
    )
    parser.addoption(
        '--sweep-depth',
        type=int,
        default=2,
        help='how deep tests/test_expression_sweep.py enumerates; 3 is minutes and has its own CI job',
    )
    parser.addoption(
        '--sweep-shard',
        default='0/1',
        help='run the i-th of n equal strides of the sweep, as `i/n`; the CI job takes one per matrix leg',
    )


@pytest.fixture(params=sorted(PORT_REFERENCES), ids=str)
def port(request: pytest.FixtureRequest) -> dict[str, Any]:
    """Each referenced model in turn: its name, its file, and what it should reach."""
    return {'name': request.param, 'spec': port_spec(request.param)} | PORT_REFERENCES[request.param]


@pytest.fixture(params=sorted(SOLVERS))
def solver_name(request: pytest.FixtureRequest) -> str:
    """Every sink that can stay loaded, skipping one this build cannot run."""
    if not SOLVERS[request.param].is_available():
        pytest.skip(f'{request.param} is not installed here')
    return str(request.param)


@pytest.fixture
def followed(monkeypatch) -> list[bool]:
    """One entry per update written along the routes, which reads nothing of the model."""
    real = routes.Routes.followed
    took: list[bool] = []

    def spied(*args: Any) -> Any:
        built = real(*args)
        took.extend([True] * (built is not None))
        return built

    monkeypatch.setattr(routes.Routes, 'followed', spied)
    return took


@pytest.fixture
def dispatch_result():
    """The dispatch model solved on the native lane, closed after the test."""
    with sps.solve(DISPATCH_YAML, dispatch_table_inputs()) as result:
        yield result


@pytest.fixture(scope='module')
def sweep() -> Sweep:
    """The scenario sweep, solved once for every test that only reads it."""
    from tests.models import scenario_sources

    return sps.solve_over(DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'))


@pytest.fixture(scope='module')
def priced() -> Sweep:
    """The overlapping-window sweep of the expression-bearing model, solved once."""
    from tests.models import SPENDING, span_sources

    return sps.solve_over(
        SPENDING,
        span_sources(12),
        sps.EachWindow('snapshot', horizon=3, lookahead=3, carry={'soc_initial': 'soc'}),
    )


@pytest.fixture
def builds(monkeypatch):
    """`spy(module)` — the models `module.build` produces from here on, live."""

    def spy(module) -> list:
        built: list = []
        original = module.build
        monkeypatch.setattr(module, 'build', lambda *a, **k: built.append(original(*a, **k)) or built[-1])
        return built

    return spy


@pytest.fixture
def expression_reader_archived(tmp_path):
    """A solve written to an archive, which carries the spec and sources back."""
    with sps.build(EXPRESSION_READER_SPEC, expression_reader_sources()) as model:
        model.solve(archive=tmp_path / 'run.zip')
    return tmp_path / 'run.zip'
