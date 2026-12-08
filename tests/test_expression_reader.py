"""`result.evaluate`: a declared name (#562) or an expression the file never named, at the solution.

The reads that are one solve and one table are in ``frozen/expression_reader.yaml``.
"""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import LanguageError, SpecsolveError
from tests.conftest import EXPRESSION_READER_SPEC, expression_reader_sources
from tests.fixtures import override

#: The module's model with a flag on the snapshot that peaks, which no entry reads.
PEAKED = {
    **EXPRESSION_READER_SPEC,
    'parameters': {
        **EXPRESSION_READER_SPEC['parameters'],
        'peak': {'dims': ['snapshot'], 'dtype': 'bool', 'missing': False},
    },
}


@pytest.fixture(scope='module')
def archive(tmp_path_factory):
    return tmp_path_factory.mktemp('expression_reader') / 'case'


@pytest.fixture(scope='module')
def result(archive):
    """One solve for the whole module, archived, so every read also proves the readers outlive the solve."""
    data = expression_reader_sources() | {'peak': pl.DataFrame({'snapshot': [0, 1, 2], 'value': [False, True, False]})}
    return sps.solve(PEAKED, data, archive=archive)


class TestWhatEvaluateReads:
    def test_a_name_or_an_expression_reads_its_value_at_the_solution(self, result, archive):
        """A declared name and its body are one expression, in either written form, and evaluate archives neither."""
        declared = result.evaluate('total_gen')
        assert declared.columns == ['snapshot', 'value'], 'an expression table is (dims…, value), dims sorted by name'
        assert dict(zip(declared['snapshot'], declared['value'], strict=True)) == pytest.approx(
            {0: 50.0, 1: 120.0, 2: 80.0}
        ), 'balance pins total_gen to load, so the reader must hand back exactly the load values'
        assert result.evaluate('sum(p, over=generator)').equals(declared), 'the body reads what the name reads'
        assert result.evaluate({'expression': 'sum(p, over=generator)'}).equals(declared), (
            "a mapping is `ExpressionBlock`'s other written form, so `evaluate` takes it too"
        )

        primal = result.primal('p')
        squared = primal.with_columns(pl.col('value') ** 2).group_by('snapshot').agg(pl.col('value').sum())
        got = result.evaluate('squared')
        assert got['snapshot'].to_list() == [0, 1, 2], 'one row per snapshot, in label order'
        assert got['value'].to_list() == pytest.approx(squared.sort('snapshot')['value'].to_list()), (
            'an entry of degree two reads p * p at the solution, summed over generators'
        )

        external = (
            primal.join(expression_reader_sources()['cost'].rename({'value': 'cost'}), on='generator')
            .group_by('snapshot')
            .agg((pl.col('value') * pl.col('cost') * 2).sum().alias('value'))
            .sort('snapshot')
        )
        table = result.evaluate('sum(p * cost * 2, over=generator)')
        assert table.columns == ['snapshot', 'value'], 'an evaluated table is (dims…, value), like a declared one'
        assert table.sort('snapshot').equals(external), 'an undeclared expression reads at the same primal'

        cases = result.evaluate(
            {'dims': ['snapshot'], 'cases': {'busy': {'when': 'peak', 'expression': 'total_gen'}}, 'otherwise': 0}
        )
        assert dict(zip(cases['snapshot'], cases['value'], strict=True)) == pytest.approx({0: 0.0, 1: 120.0, 2: 0.0}), (
            '`cases:` holds only where peak does, which no single string can say, and otherwise supplies the rest'
        )

        written = {p.stem for p in (archive / 'answer' / 'expression').glob('*.parquet')}
        assert written == set(EXPRESSION_READER_SPEC['expressions']), (
            'an archive holds the declared names, and evaluate adds none: a quantity worth keeping is worth declaring'
        )

    @pytest.mark.parametrize(
        ('expression', 'named'),
        [
            pytest.param('nope', 'nope', id='an-unknown-name'),
            pytest.param('sum(p * co2_rate, over=generator)', 'co2_rate', id='a-parameter-the-model-never-declared'),
        ],
    )
    def test_a_name_the_model_does_not_declare_is_refused_rather_than_read_as_a_gap(self, result, expression, named):
        """A read reaches the solved model's own entries and no further."""
        with pytest.raises(LanguageError, match=named):
            result.evaluate(expression)

    def test_a_dual_on_a_solve_that_left_none_is_refused_by_name_and_a_closed_result_refuses_all(self):
        """An integer variable leaves no duals, so the entry reading one is refused and every other entry reads."""
        with sps.build(
            override(EXPRESSION_READER_SPEC, **{'variables.p.domain': 'integer'}), expression_reader_sources()
        ) as model:
            outcome = model.solve()
        with pytest.raises(SpecsolveError, match='duals are undefined'):
            outcome.evaluate('price')
        assert outcome.evaluate('spend').height == 3, 'the refusal is per entry, not per result'
        outcome.close()
        with pytest.raises(SpecsolveError, match='closed'):
            outcome.evaluate('spend')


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
    def test_evaluate_off_an_archive_reads_the_archived_solution(
        self, result, expression_reader_archived, expression, tmp_path
    ):
        """Read whole, or scanned with its tables left on disk, an archive rebuilds the model at the archived primal."""
        live = result.evaluate(expression)
        keys = live.columns[:-1]
        for opened in (
            sps.read_archive(expression_reader_archived),
            sps.scan_archive(expression_reader_archived, into=tmp_path / 'unpacked'),
        ):
            assert opened.evaluate(expression).sort(keys).equals(live.sort(keys)), (
                'an archived evaluate reads the archived primal, so it matches the live answer'
            )
