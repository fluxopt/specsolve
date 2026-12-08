"""A written ``.lp`` or ``.mps`` file is the model the engine solves, the same bytes every time (#109).

The file is checked by solving it, since MPS is column-major and the claim is "the same model", not "these bytes"; with
``names=True`` each row read back by name holds the terms [`Model.row`][] reads off the build at that coordinate.
"""

from __future__ import annotations

import datetime
import hashlib
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest

import specsolve as sps
from specsolve._sinks import WRITERS
from specsolve.errors import SpecsolveError
from tests.conftest import (
    DISPATCH_SPEC,
    PORT_REFERENCES,
    expanded,
    override,
    port_sources,
    port_spec,
    scaled_dispatch,
    solve_written_file,
)
from tests.models import (
    MPS_TEXT_COMMITMENT,
    MPS_TEXT_COMMITMENT_DATA,
    MPS_TEXT_DISPATCH_DATA,
    MPS_TEXT_FREE_DATA,
    MPS_TEXT_FREE_SPEC,
    MPS_TEXT_QUADRATIC_ROW_SPEC,
    QUADRATIC_COST,
    SOS_DATA,
    lp_text_bits,
    sos_best,
    sos_spec,
)

if TYPE_CHECKING:
    from pathlib import Path

SUFFIXES = ['.lp', '.mps']

#: A variable absent where ``cap`` is 0, a scalar beside it, and a constraint
#: whose middle row a ``where`` leaves out, so the rows after it renumber.
MASKED_SPEC: dict[str, Any] = {
    'dimensions': {'i': {'dtype': 'int'}, 'j': {'dtype': 'int'}},
    'parameters': {'a': {'dims': ['i', 'j'], 'missing': 'absent'}, 'cap': {'dims': ['j']}},
    'variables': {
        'x': {'dims': ['j'], 'where': 'cap > 0', 'bounds': {'lower': 0, 'upper': 10}},
        'total': {'dims': [], 'bounds': {'lower': 0}},
    },
    'constraints': {
        'c': {'dims': ['i'], 'where': 'i != 1', 'expression': 'sum(a * x, over=j) >= 4'},
        'counted': {'dims': [], 'expression': 'total == sum(x, over=j)'},
        'capped': {'dims': ['j'], 'expression': 'x <= cap'},
    },
    'objective': {'sense': 'minimize', 'expression': 'total'},
}

MASKED_DATA = {
    'i': [0, 1, 2],
    'j': [0, 1, 2],
    'cap': pl.DataFrame({'j': [0, 1, 2], 'value': [5.0, 0.0, 7.0]}),
    'a': pl.DataFrame({'i': [0, 0, 2], 'j': [0, 2, 2], 'value': [1.0, 2.0, 3.0]}),
}

#: One row over three columns whose every number a naive formatter rounds:
#: repeating binary fractions, a sum that is not its own literal, a negative
#: coefficient, and magnitudes far from one that HiGHS still keeps as written.
ROUND_TRIP_SPEC = {
    'dimensions': {'g': {}},
    'parameters': {'eff': {'dims': ['g']}, 'cap': {'dims': ['g']}, 'cost': {'dims': ['g']}, 'need': {'dims': []}},
    'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
    'constraints': {'meet': {'dims': [], 'expression': 'sum(p * eff, over=g) >= need'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost, over=g)'},
}

ROUND_TRIP_NUMBERS = {
    'eff': [0.1, -1 / 3, 123456789.12345679],
    'cap': [7 / 3, 0.1 + 0.2, 9.87654321e12],
    'cost': [2 / 3, 0.3, 1e-7],
    'need': [0.7],
}

#: Two labels that clean to one name, on a variable and on a constraint alone.
SHARED = [
    pytest.param(
        {'p': {'dims': ['g'], 'bounds': {'lower': 1, 'upper': 5}}}, {}, 'sum(p)', "variable 'p'", id='a-variable'
    ),
    pytest.param(
        {'q': {'dims': [], 'bounds': {'lower': 0}}},
        {'floor': {'dims': ['g'], 'expression': 'q >= lo'}},
        'q',
        "constraint 'floor'",
        id='a-constraint',
    ),
]


def _highs(path: Path) -> Any:
    import highspy

    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    h.readModel(str(path))
    return h


def _rows_by_name(path: Path) -> dict[str, dict[str, float]]:
    """Each row HiGHS reads back, as ``{column name: coefficient}`` under its own name."""
    lp = _highs(path).getLp()
    rows: dict[str, dict[str, float]] = {name: {} for name in lp.row_names_}
    matrix = lp.a_matrix_
    for col, col_name in enumerate(lp.col_names_):
        for k in range(matrix.start_[col], matrix.start_[col + 1]):
            rows[lp.row_names_[matrix.index_[k]]][col_name] = matrix.value_[k]
    return rows


def _labels(coordinate: str) -> str:
    """``snapshot=1, generator=wind`` as a named file spells it, ``1,wind``."""
    return ','.join(part.split('=', 1)[1] for part in coordinate.split(', ')) if coordinate else ''


def _gurobi_objective(path: Path) -> float:
    """What Gurobi reads *path* to, for a section HiGHS refuses: a quadratic row or a set."""
    gp = pytest.importorskip('gurobipy', reason='no reader here takes a quadratic row or an SOS section without it')
    with gp.Env(params={'OutputFlag': 0}) as env, gp.read(str(path), env) as model:
        model.optimize()
        return model.ObjVal


class TestTheFileIsTheModel:
    @pytest.mark.parametrize(
        ('spec', 'data', 'suffix'),
        [
            *(pytest.param(DISPATCH_SPEC, MPS_TEXT_DISPATCH_DATA, s, id=f'lp{s}') for s in SUFFIXES),
            *(pytest.param(MPS_TEXT_COMMITMENT, MPS_TEXT_COMMITMENT_DATA, s, id=f'milp{s}') for s in SUFFIXES),
            *(
                pytest.param(MPS_TEXT_FREE_SPEC, MPS_TEXT_FREE_DATA, s, id=f'free-and-bounded-columns{s}')
                for s in SUFFIXES
            ),
            *(pytest.param(MASKED_SPEC, MASKED_DATA, s, id=f'masked-and-dropped-rows{s}') for s in SUFFIXES),
            pytest.param(QUADRATIC_COST.spec, QUADRATIC_COST.sources, '.lp', id='a-quadratic-objective.lp'),
        ],
    )
    def test_a_numbered_and_a_named_file_reach_the_engines_optimum_and_name_every_row_rightly(
        self, spec: Any, data: Any, suffix: str, tmp_path: Path
    ) -> None:
        """Names against [`Model.row`][], by coordinate: a name list shifted by one names some row's terms wrongly."""
        numbered, named = tmp_path / f'numbered{suffix}', tmp_path / f'named{suffix}'
        with sps.build(spec, data) as model:
            direct = model.solve(outputs={'activity'})
            model.write(numbered)
            model.write(named, names=True)
            expected = {}
            for constraint, declared in sps.check(spec).constraints.items():
                built_at = direct.activity(constraint).drop('value')
                for coordinate in built_at.iter_rows(named=True) if declared.dims else [{}]:
                    built = model.row(constraint, **coordinate)
                    label = ','.join(str(coordinate[d]) for d in declared.dims)
                    expected[f'{constraint}({label})'] = {
                        f'{t["variable"]}({_labels(t["coordinate"])})': t['coefficient']
                        for t in built.terms.iter_rows(named=True)
                    }
        assert solve_written_file(numbered) == pytest.approx(direct.objective), 'the file is not the solved model'
        assert solve_written_file(named) == pytest.approx(direct.objective), 'naming changed the model'
        assert _rows_by_name(named) == expected, 'a row name labels another row, or its terms'

    @pytest.mark.parametrize('suffix', SUFFIXES)
    @pytest.mark.parametrize('name', sorted(PORT_REFERENCES), ids=str)
    def test_every_referenced_model_reaches_its_optimum_through_the_file(
        self, name: str, suffix: str, tmp_path: Path
    ) -> None:
        """The corpus at its own sizes, written out so a set reaches HiGHS as binaries, where a collision would turn up."""
        for names in (False, True):
            path = sps.write(expanded(port_spec(name)), port_sources(name), tmp_path / f'{names}{suffix}', names=names)
            assert solve_written_file(path) == pytest.approx(PORT_REFERENCES[name]['objective'], rel=1e-6), (
                f'the file, names={names}, misses the published optimum to 1e-6'
            )

    @pytest.mark.parametrize('suffix', SUFFIXES)
    @pytest.mark.parametrize('sos_type', [1, 2])
    def test_a_set_survives_the_file(self, sos_type: int, suffix: str, tmp_path: Path) -> None:
        """SOS against the enumerated optimum, read by Gurobi since HiGHS refuses the section."""
        for names in (False, True):
            path = sps.write(sos_spec(sos_type), SOS_DATA, tmp_path / f'{names}{suffix}', names=names)
            assert _gurobi_objective(path) == pytest.approx(sos_best(sos_type)), (
                f'the sets, names={names}, do not restrict what they should'
            )

    @pytest.mark.parametrize(
        'first', [pytest.param(False, id='declared-last'), pytest.param(True, id='declared-first')]
    )
    def test_a_named_quadratic_constraint_reaches_the_numbered_optimum_under_its_own_name(
        self, first: bool, tmp_path: Path
    ) -> None:
        """A quadratic row is built after every linear one, so the names follow the build, not the file."""
        coupled = {'coupled': MPS_TEXT_QUADRATIC_ROW_SPEC['constraints']['coupled']}
        linear = QUADRATIC_COST.spec['constraints']
        spec = {**MPS_TEXT_QUADRATIC_ROW_SPEC, 'constraints': {**coupled, **linear} if first else {**linear, **coupled}}
        numbered = sps.write(spec, QUADRATIC_COST.sources, tmp_path / 'numbered.lp')
        named = sps.write(spec, QUADRATIC_COST.sources, tmp_path / 'named.lp', names=True)
        assert _gurobi_objective(named) == pytest.approx(_gurobi_objective(numbered)), 'naming changed the model'
        import gurobipy as gp

        with gp.Env(params={'OutputFlag': 0}) as env, gp.read(str(named), env) as model:
            quadratic = {q.QCName.split('(')[0] for q in model.getQConstrs()}
            rows = {c.ConstrName.split('(')[0] for c in model.getConstrs()}
        assert quadratic == {'coupled'}, "a quadratic row carries a linear constraint's name"
        assert 'coupled' not in rows, "a linear row carries the quadratic constraint's name"

    def test_each_named_column_reads_back_the_value_the_engine_solved(self, tmp_path: Path) -> None:
        """The dispatch optimum is unique, so HiGHS's value under a name is the engine's value at that coordinate."""
        with sps.build(DISPATCH_SPEC, MPS_TEXT_DISPATCH_DATA) as model:
            model.write(tmp_path / 'model.lp', names=True)
            primal = model.solve().primal('p')
        expected = {f'p({row["generator"]},{row["snapshot"]})': row['value'] for row in primal.iter_rows(named=True)}
        h = _highs(tmp_path / 'model.lp')
        h.run()
        read = dict(zip(h.getLp().col_names_, h.getSolution().col_value, strict=True))
        assert read == pytest.approx(expected), 'a column name labels another coordinate'

    @pytest.mark.parametrize('suffix', sorted(WRITERS))
    def test_one_model_writes_the_same_bytes_every_time(self, suffix: str, tmp_path) -> None:
        """A model sized well past one morsel is written to the same bytes every time, in every format (#109)."""
        spec, sources = scaled_dispatch(n_generators=20, n_snapshots=200)
        written = set()
        for attempt in range(3):
            path = sps.write(spec, sources, tmp_path / f'{attempt}{suffix}')
            written.add(hashlib.sha256(path.read_bytes()).hexdigest())
        assert len(written) == 1, f'three writes of one model produced different {suffix} bytes'


class TestEveryNumberIsWrittenExactly:
    def test_written_bounds_and_costs_are_bit_exact(self, tmp_path: Path) -> None:
        """End to end: awkward data in, the same doubles back out of the LP text."""
        upper = [1 / 3, 1e-17]
        cost = [2 / 3, 1.7976931348623157e308]
        data = {
            'generator': ['wind', 'gas'],
            'p_max': pl.DataFrame({'generator': ['wind', 'gas'], 'value': upper}),
            'cost': pl.DataFrame({'generator': ['wind', 'gas'], 'value': cost}),
            'snapshot': pl.DataFrame({'snapshot': [0]}),
            'load': pl.DataFrame({'snapshot': [0], 'value': [0.0]}),
        }
        text = sps.write(DISPATCH_SPEC, data, tmp_path / 'model.lp').read_text()
        section = text.split('bounds\n')[1].split('\nend')[0]
        written = sorted(float(line.rsplit('<=', 1)[1]) for line in section.strip().splitlines())
        assert written == sorted(upper), 'every upper bound reads back as the double it was'
        objective = text.split('obj:\n')[1].split('\ns.t.')[0]
        coefficients = sorted(float(line.split(' x')[0]) for line in objective.strip().splitlines())
        assert coefficients == sorted(cost), 'every cost reads back as the double it was'

    @pytest.mark.parametrize('suffix', SUFFIXES)
    def test_a_solver_reads_back_every_number_the_file_holds(self, suffix: str, tmp_path: Path) -> None:
        """Through HiGHS's own reader, from both sinks: costs, bounds, coefficients and constant."""
        g = ['a', 'b', 'c']
        data = {
            'g': g,
            **{name: pl.DataFrame({'g': g, 'value': v}) for name, v in ROUND_TRIP_NUMBERS.items() if name != 'need'},
            'need': pl.DataFrame({'value': ROUND_TRIP_NUMBERS['need']}),
        }
        lp = _highs(sps.write(ROUND_TRIP_SPEC, data, tmp_path / f'model{suffix}')).getLp()
        read = {
            'cost': list(lp.col_cost_),
            'cap': list(lp.col_upper_),
            'eff': list(lp.a_matrix_.value_),
            'need': list(lp.row_lower_),
        }
        for name, expected in ROUND_TRIP_NUMBERS.items():
            assert [lp_text_bits(x) for x in read[name]] == [lp_text_bits(x) for x in expected], (
                f'{name} must read back bit for bit, in index order: {read[name]} != {expected}'
            )


class TestTheFormatsOwnSpelling:
    @pytest.mark.parametrize(
        ('sense', 'suffix', 'opening'),
        [
            pytest.param('minimize', '.lp', 'min\n', id='lp-minimize'),
            pytest.param('maximize', '.lp', 'max\n', id='lp-maximize'),
            pytest.param(None, '.lp', 'min\n', id='lp-no-objective-at-all'),
            pytest.param('maximize', '.mps', 'NAME\nOBJSENSE\n    MAX\n', id='mps-maximize-before-rows'),
        ],
    )
    def test_the_direction_is_the_files_own_word(self, sense: str | None, suffix: str, opening: str, tmp_path) -> None:
        """LP opens with a direction even over nothing; MPS minimises unless ``OBJSENSE`` says otherwise."""
        schema, data = scaled_dispatch(n_generators=2, n_snapshots=3)
        if sense is None:
            schema = {k: v for k, v in schema.items() if k != 'objective'}
        else:
            schema = override(schema, **{'objective.sense': sense})
        text = sps.write(schema, data, tmp_path / f'model{suffix}').read_text()
        assert text.startswith(opening), 'the opening keyword is the direction the file asked for'

    def test_section_keywords_survive_sections_far_larger_than_a_buffer(self, tmp_path: Path) -> None:
        """The sink writes the keywords and polars the sections, on one handle, which megabyte sections would show."""
        n_generators, n_snapshots = 50, 2000
        lp = sps.write(*scaled_dispatch(n_generators, n_snapshots), tmp_path / 'model.lp')
        lines = lp.read_text().splitlines()

        keywords = ['min', 'obj:', 's.t.', 'bounds', 'end']
        at = [i for i, line in enumerate(lines) if line in keywords]
        assert [lines[i] for i in at] == keywords, 'a section keyword is missing, doubled or out of order'
        variables = n_generators * n_snapshots
        assert lp.stat().st_size > 4_000_000, 'sections too small for the buffer boundary to be crossed'
        assert sum(1 for line in lines[at[1] + 1 : at[2]] if line.startswith(('+', '-'))) == variables, 'every cost'
        assert sum(1 for line in lines[at[3] + 1 : at[4]] if ' <= x' in line) == variables, 'every bound'

    def test_quadratic_rows_keep_their_order_and_their_parts_in_place(self, tmp_path: Path) -> None:
        """The quadratic rows are one sorted stream, so its key decides every line's place: a term, a pair, a row."""
        schema = {
            'dimensions': {'g': {'dtype': 'str'}},
            'parameters': {'floor': {'dims': []}},
            'variables': {
                'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}},
                'q': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}},
            },
            'constraints': {
                'coupled': {'dims': ['g'], 'expression': 'p * q + q + p >= floor'},
                'squares': {'dims': [], 'expression': 'sum(p * p, over=g) <= 40'},
            },
            'objective': {'sense': 'minimize', 'expression': 'sum(p + q, over=g)'},
        }
        lp = sps.write(schema, {'g': ['a', 'b'], 'floor': pl.DataFrame({'value': [4.0]})}, tmp_path / 'model.lp')
        constraints = lp.read_text().split('s.t.\n\n')[1].split('\n\nbounds')[0]
        assert constraints.splitlines() == [
            'c0:', '+1.0 x0', '+1.0 x2', '+ [', '+1.0 x0 * x2', '] >= 4.0',
            'c1:', '+1.0 x1', '+1.0 x3', '+ [', '+1.0 x1 * x3', '] >= 4.0',
            'c2:', '+ [', '+1.0 x0 ^ 2', '+1.0 x1 ^ 2', '] <= 40.0',
        ], 'each row is header, linear terms by column, bracketed pairs, then its footer, in row order'  # fmt: skip

    def test_an_objective_constant_is_written_negated_in_mps(self, tmp_path: Path) -> None:
        """MPS carries the constant as the objective row's ``RHS`` entry, sign flipped."""
        spec = DISPATCH_SPEC | {'objective': DISPATCH_SPEC['objective'] | {'expression': 'sum(p * cost) + 12.5'}}
        with sps.build(spec, MPS_TEXT_DISPATCH_DATA) as model:
            direct = model.solve().objective
            model.write(tmp_path / 'model.mps')
        assert '    rhs obj -12.5\n' in (tmp_path / 'model.mps').read_text(), 'the objective row RHS, negated'
        assert solve_written_file(tmp_path / 'model.mps') == pytest.approx(direct)

    def test_only_the_integer_columns_are_wrapped_in_markers(self, tmp_path: Path) -> None:
        """The markers are positional, so what they enclose is checked against the LP file's own ``binary`` section."""
        with sps.build(MPS_TEXT_COMMITMENT, MPS_TEXT_COMMITMENT_DATA) as model:
            model.write(tmp_path / 'model.mps')
            model.write(tmp_path / 'model.lp')
        section = (tmp_path / 'model.mps').read_text().split('COLUMNS\n')[1].split('RHS\n')[0]
        wrapped, depth = set(), 0
        for line in section.splitlines():
            if 'INTORG' in line:
                depth += 1
            elif 'INTEND' in line:
                depth -= 1
            elif depth:
                wrapped.add(line.split()[0])
        assert depth == 0, 'every INTORG needs its INTEND'
        binaries = (tmp_path / 'model.lp').read_text().split('\nbinary\n')[1].split('\n\n')[0]
        assert wrapped == set(binaries.split()), 'the two writers disagree about which columns are integral'

    def test_every_column_reaches_mps_with_both_bounds_in_the_formats_own_spelling(self, tmp_path: Path) -> None:
        """``MI``/``PL`` rather than a number MPS cannot write, and a column in no row is named all the same."""
        text = sps.write(MPS_TEXT_FREE_SPEC, MPS_TEXT_FREE_DATA, tmp_path / 'model.mps').read_text()
        bounds = text.split('BOUNDS\n')[1].split('ENDATA')[0]
        assert {line.split()[0] for line in bounds.strip().splitlines()} == {'LO', 'UP', 'MI', 'PL'}, (
            'every column is written with both its bounds, infinite or not'
        )
        assert bounds.index(' UP ') > bounds.rindex(' MI '), (
            'every lower bound precedes every upper, so no reader has to guess one from a negative UP'
        )
        named = {line.split()[0] for line in text.split('COLUMNS\n')[1].split('RHS\n')[0].splitlines()}
        bounded = {line.split()[2] for line in bounds.strip().splitlines()}
        assert named == bounded, 'a column the file bounds but never names is a column the reader does not have'


class TestWhatAFileCannotSpell:
    def test_a_format_nothing_writes_names_both_of_the_ones_that_do(self, tmp_path: Path) -> None:
        """The registry's error is where a caller learns MPS shipped."""
        with pytest.raises(ValueError, match=r"unknown output format '\.nc' — this build writes \.lp, \.mps"):
            sps.write(DISPATCH_SPEC, MPS_TEXT_DISPATCH_DATA, tmp_path / 'model.nc')

    @pytest.mark.parametrize(
        'spec',
        [
            pytest.param(QUADRATIC_COST.spec, id='a-quadratic-objective'),
            pytest.param(MPS_TEXT_QUADRATIC_ROW_SPEC, id='a-quadratic-constraint'),
        ],
    )
    def test_a_construct_mps_cannot_spell_is_refused_rather_than_written(self, spec: Any, tmp_path: Path) -> None:
        """Written without its quadratic section the file parses, solves, and is a different model: 30.0 against 9.0."""
        with pytest.raises(SpecsolveError, match=r"the '\.mps' sink cannot take a quadratic"):
            sps.write(spec, QUADRATIC_COST.sources, tmp_path / 'model.mps')
        lp = sps.write(spec, QUADRATIC_COST.sources, tmp_path / 'model.lp')
        assert '[' in lp.read_text(), 'the same model is a section the LP writer does emit'

    @pytest.mark.parametrize('suffix', SUFFIXES)
    @pytest.mark.parametrize(
        ('label', 'dtype', 'written'),
        [
            pytest.param('north sea', 'str', 'p(north_sea)', id='a-space'),
            pytest.param('H2+CH4', 'str', 'p(H2_CH4)', id='an-operator'),
            pytest.param('a,b', 'str', 'p(a_b)', id='the-separator'),
            pytest.param('f(x)', 'str', 'p(f_x_)', id='the-brackets'),
            pytest.param('Zürich', 'str', 'p(Zürich)', id='a-letter-outside-ascii'),
            pytest.param('#1@x.y', 'str', 'p(#1@x.y)', id='punctuation-the-readers-take'),
            pytest.param(
                datetime.datetime(2030, 1, 1, 6), 'datetime', 'p(2030_01_01_06_00_00.000000)', id='a-datetime-in-iso'
            ),
        ],
    )
    def test_a_label_the_format_cannot_hold_is_written_with_an_underscore(
        self, label: object, dtype: str, written: str, suffix: str, tmp_path: Path
    ) -> None:
        spec = {
            'dimensions': {'g': {'dtype': dtype}},
            'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 1, 'upper': 5}}},
            'objective': {'sense': 'minimize', 'expression': 'sum(p, over=g)'},
        }
        path = sps.write(spec, {'g': [label]}, tmp_path / f'model{suffix}', names=True)
        assert _highs(path).getLp().col_names_ == [written], f'{label!r} did not come back as {written!r}'

    @pytest.mark.parametrize('suffix', SUFFIXES)
    def test_an_entry_named_like_a_keyword_still_reads_back(self, suffix: str, tmp_path: Path) -> None:
        """``end`` and ``st`` close and open LP sections; the parentheses of an entry with no dimensions keep them names."""
        spec = {
            'variables': {'end': {'dims': [], 'bounds': {'lower': 0}}},
            'constraints': {'st': {'dims': [], 'expression': 'end >= 3'}},
            'objective': {'sense': 'minimize', 'expression': 'end'},
        }
        path = sps.write(spec, {}, tmp_path / f'model{suffix}', names=True)
        assert solve_written_file(path) == pytest.approx(3.0), 'the reader took a keyword for the end of a section'
        assert _rows_by_name(path) == {'st()': {'end()': 1.0}}, 'the scalar names are spelled with their parentheses'

    @pytest.mark.parametrize('suffix', SUFFIXES)
    @pytest.mark.parametrize(('variables', 'constraints', 'objective', 'named'), SHARED)
    def test_two_labels_that_write_as_one_name_are_refused_by_check_and_by_write(
        self, variables: dict[str, Any], constraints: dict[str, Any], objective: str, named: str, suffix, tmp_path
    ) -> None:
        """A reader takes one name twice as one column, or refuses the file; a numbered file has no label to share."""
        spec = {
            'dimensions': {'g': {'dtype': 'str'}},
            'parameters': {'lo': {'dims': ['g']}},
            'variables': variables,
            'constraints': constraints,
            'objective': {'sense': 'minimize', 'expression': objective},
        }
        with sps.build(spec, {'g': ['a b', 'a_b'], 'lo': {'a b': 1.0, 'a_b': 2.0}}) as model:
            model.check_sink(suffix)
            with pytest.raises(SpecsolveError, match=named) as checked:
                model.check_sink(suffix, names=True)
            with pytest.raises(
                SpecsolveError, match=rf"{named} writes the coordinates \('a b',\) and \('a_b',\)"
            ) as written:
                model.write(tmp_path / f'model{suffix}', names=True)
            with pytest.raises(
                SpecsolveError, match=r"names= is read by a written file \(\.lp, \.mps\), not by 'highs'"
            ):
                model.check_sink('highs', names=True)
        assert str(checked.value) == str(written.value), 'check and write refuse a shared name in the same words'
        assert not (tmp_path / f'model{suffix}').exists(), 'a refused write leaves no file behind'
