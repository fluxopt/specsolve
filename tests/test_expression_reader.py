"""`result.evaluate`: a declared name (#562) or an expression the file never named, at the solution.

The reads that are one solve and one table are in ``frozen/expression_reader.yaml``.
"""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from specsolve import _api as api
from specsolve._engine.queries import QueryBuilder
from specsolve.errors import LanguageError, SpecsolveError
from tests.fixtures import override

SPEC = {
    'dimensions': {
        'snapshot': {'dtype': 'int', 'ordered': True},
        'generator': {'dtype': 'str'},
    },
    'parameters': {
        'p_max': {'dims': ['generator']},
        'cost': {'dims': ['generator']},
        'load': {'dims': ['snapshot']},
    },
    'variables': {
        'p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0, 'upper': 'p_max'}},
    },
    'expressions': {
        'total_gen': 'sum(p, over=generator)',
        'spend': 'sum(p * cost, over=generator)',
        'answer': '21 * 2',
        'total_cost': 'sum(sum(p * cost, over=generator), over=snapshot)',
        'squared': 'sum(p * p, over=generator)',
        'price': 'dual(balance)',
        'weighted': 'dual(balance) * total_gen',
        'rational': '1 / (1 + total_gen)',
    },
    'constraints': {
        'balance': {'dims': ['snapshot'], 'expression': 'total_gen == load'},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(sum(p * cost, over=generator), over=snapshot)'},
}


def sources() -> dict[str, pl.DataFrame]:
    return {
        'snapshot': [0, 1, 2],
        'generator': ['g1', 'g2'],
        'p_max': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [100.0, 100.0]}),
        'cost': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [10.0, 20.0]}),
        'load': pl.DataFrame({'snapshot': [0, 1, 2], 'value': [50.0, 120.0, 80.0]}),
    }


@pytest.fixture(scope='module')
def result():
    """One solve for the whole module, which `sps.solve` closes, so every read also proves the readers outlive it."""
    return sps.solve(SPEC, sources())


class TestADeclaredName:
    def test_a_referenced_expression_reads_the_value_its_constraint_pinned(self, result):
        table = result.evaluate('total_gen')
        assert table.columns == ['snapshot', 'value'], (
            'an expression table is (dims…, value), dimensions sorted by name'
        )
        got = dict(zip(table['snapshot'], table['value'], strict=True))
        assert got == pytest.approx({0: 50.0, 1: 120.0, 2: 80.0}), (
            'balance pins total_gen to load, so the reader must hand back exactly the load values'
        )

    def test_an_unknown_name_is_refused_as_a_name_the_model_does_not_declare(self, result):
        with pytest.raises(LanguageError, match='nope'):
            result.evaluate('nope')

    def test_a_build_queries_no_expression_and_a_read_queries_exactly_one(self, monkeypatch):
        queried = []
        original = QueryBuilder.expression

        def counting(self, expr, context, **kwargs):
            queried.append(context)
            return original(self, expr, context, **kwargs)

        monkeypatch.setattr(QueryBuilder, 'expression', counting)
        with sps.build(SPEC, sources()) as model:
            named = [c for c in queried if c.startswith('named expression')]
            assert named == [], 'a build queries no named expression — fifty declared and none read must cost none'
            assert len(queried) == 2 * len(SPEC['constraints']) + 1, (
                'a model declaring expressions queries exactly what one without them queries: '
                'each constraint side, and the objective'
            )
            outcome = model.solve()
            named = [c for c in queried if c.startswith('named expression')]
            assert named == [], 'a solve queries none either — the readers it hands out are thunks'
            outcome.evaluate('spend')
            named = [c for c in queried if c.startswith('named expression')]
            assert named == ["named expression 'spend'"], 'reading one expression queries that one expression'

    def test_a_closed_result_refuses_an_expression_read(self):
        with sps.build(SPEC, sources()) as model:
            outcome = model.solve()
        outcome.close()
        with pytest.raises(SpecsolveError, match='closed'):
            outcome.evaluate('spend')


class TestDegreeTwoAndDuals:
    def test_an_entry_of_degree_two_reads_the_primal_squared(self, result):
        """The language holds an entry the math never reads to no degree, and by a read every variable is a number."""
        primal = result.primal('p')
        want = (
            primal.with_columns(pl.col('value') ** 2).group_by('snapshot').agg(pl.col('value').sum()).sort('snapshot')
        )
        got = result.evaluate('squared')
        assert got['snapshot'].to_list() == want['snapshot'].to_list(), 'one row per snapshot, in label order'
        assert got['value'].to_list() == pytest.approx(want['value'].to_list()), (
            'p * p at the solution is each primal squared, summed over generators'
        )

    def test_a_dual_on_a_solve_that_left_none_is_refused_by_name(self):
        """An integer variable leaves no duals, so the entry reading one is refused and every other entry reads."""
        result = sps.solve(override(SPEC, **{'variables.p.domain': 'integer'}), sources())
        with pytest.raises(SpecsolveError, match='duals are undefined'):
            result.evaluate('price')
        assert result.evaluate('spend').height == 3, 'the refusal is per entry, not per result'


@pytest.fixture
def archived(tmp_path):
    """A solve written to an archive, which carries the spec and sources back."""
    with sps.build(SPEC, sources()) as model:
        model.solve(archive=tmp_path / 'run.zip')
    return tmp_path / 'run.zip'


class TestAnExpressionTheFileNeverNamed:
    def test_a_declared_name_and_the_body_it_stands_for_read_one_value(self, result):
        """`evaluate` substitutes a declared name where it stands, so the name and its body are one expression."""
        declared = result.evaluate('total_gen')
        written = result.evaluate('sum(p, over=generator)')
        assert declared.equals(result.evaluate('total_gen')), 'a declared name is served by the reader that holds it'
        assert written.equals(declared), "the body reads what the name reads, the name being the body's own spelling"

    def test_an_expression_the_file_never_declared_reads_what_the_primal_implies(self, result):
        external = (
            result.primal('p')
            .join(sources()['cost'].rename({'value': 'cost'}), on='generator')
            .group_by('snapshot')
            .agg((pl.col('value') * pl.col('cost') * 2).sum().alias('value'))
            .sort('snapshot')
        )
        table = result.evaluate('sum(p * cost * 2, over=generator)')
        assert table.columns == ['snapshot', 'value'], 'an evaluated table is (dims…, value), like a declared one'
        assert table.sort('snapshot').equals(external), (
            'an expression nothing declared is evaluated at the same primal a declared one is'
        )

    def test_a_mapping_is_the_other_form_the_language_writes_an_expression_in(self, result):
        """A bare string and a mapping are `ExpressionBlock`'s two written forms, so `evaluate` takes both."""
        assert result.evaluate({'expression': 'sum(p, over=generator)'}).equals(result.evaluate('total_gen'))

    def test_a_mapping_carries_the_cases_a_string_cannot_say(self):
        """`cases:` is why the mapping form is not sugar: a region-varying quantity has no spelling as one string."""
        spec = {
            **SPEC,
            'parameters': {**SPEC['parameters'], 'peak': {'dims': ['snapshot'], 'dtype': 'bool', 'missing': False}},
        }
        data = sources() | {'peak': pl.DataFrame({'snapshot': [0, 1, 2], 'value': [False, True, False]})}
        table = sps.solve(spec, data).evaluate(
            {
                'dims': ['snapshot'],
                'cases': {'busy': {'when': 'peak', 'expression': 'total_gen'}},
                'otherwise': 0,
            }
        )
        got = dict(zip(table['snapshot'], table['value'], strict=True))
        assert got == pytest.approx({0: 0.0, 1: 120.0, 2: 0.0}), (
            'the case holds only where peak does, and otherwise supplies the rest'
        )

    def test_a_name_the_model_does_not_declare_is_refused_rather_than_read_as_a_gap(self, result):
        """A read reaches the solved model's own entries and no further, so a new parameter is named as missing."""
        with pytest.raises(LanguageError, match='co2_rate'):
            result.evaluate('sum(p * co2_rate, over=generator)')

    def test_an_evaluated_expression_names_nothing_and_so_is_not_a_kind(self, tmp_path):
        """It is not archived or enumerated: a quantity worth keeping across runs is worth declaring."""
        with sps.solve(SPEC, sources(), archive=tmp_path / 'case') as archived:
            archived.evaluate('sum(p, over=generator)')
        written = {p.stem for p in (tmp_path / 'case' / 'answer' / 'expression').glob('*.parquet')}
        assert written == set(SPEC['expressions']), 'an archive holds the declared names, and evaluate adds none'


class TestOffAnArchive:
    @pytest.mark.parametrize(
        'expression',
        [
            pytest.param('sum(p * p_max, over=generator)', id='over-a-parameter'),
            pytest.param('sum(p * p, over=generator)', id='nonlinear'),
            pytest.param('dual(balance)', id='a-dual'),
            pytest.param('dual(balance) * total_gen', id='a-dual-times-an-expression'),
        ],
    )
    def test_evaluate_off_an_archive_read_whole_reads_the_archived_solution(self, result, archived, expression):
        """A quantity the file never named reads off an archive read whole, at the values the solve left."""
        read_back = sps.read_archive(archived).evaluate(expression)
        live = result.evaluate(expression)
        keys = live.columns[:-1]
        assert read_back.sort(keys).equals(live.sort(keys)), (
            'an archived evaluate rebuilds the model and reads the archived primal, so it matches the live answer'
        )

    def test_evaluate_off_a_scanned_archive_reads_the_same(self, result, archived, tmp_path):
        """`scan_archive` leaves the tables on disk, and evaluate rebuilds against them just the same."""
        read_back = sps.scan_archive(archived, into=tmp_path / 'unpacked').evaluate('sum(p * p_max, over=generator)')
        live = result.evaluate('sum(p * p_max, over=generator)')
        keys = live.columns[:-1]
        assert read_back.sort(keys).equals(live.sort(keys)), (
            'a scanned archive evaluates against the tables left on disk'
        )

    def test_a_declared_name_off_an_archive_is_served_from_disk_not_compiled(self, archived, monkeypatch):
        """A declared name was written, so it reads back without a rebuild; only another name reaches the reader."""
        monkeypatch.setattr(api, 'expression_node', lambda *a, **k: pytest.fail('a declared name must not lower'))
        table = sps.read_archive(archived).evaluate('total_gen')
        assert table.columns == ['snapshot', 'value'], 'a declared name off an archive reads its written table'
