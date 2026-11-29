"""Hold the converter to PyPSA's LP on every rung of the PyPSA ladder, and count what the rungs build between them.

`carbon_management` builds 14 of the 100 variables of PyPSA's spec and 40 of
its 376 constraints, so its one LP says nothing of the rest. Each rung of
`differential/pypsa/rungs/` is a small network that switches on more of the
formulation. Two steps, since PyPSA pins a mathspec of its own:

    uv run --python 3.12 \\
        --with "pypsa @ git+https://github.com/PyPSA/PyPSA@7f36f24f27ae84e67387dc770620ec6fc989baaf" \\
        python -m bench.ab.carbon_management_unified.coverage capture ../mathspec rungs/
    pixi run python -m bench.ab.carbon_management_unified.coverage check rungs/

`capture` writes each rung's spec and sources where PyPSA hands them over,
as `../carbon_management/capture.py` does, with the rung's own `OPTIMIZE`
and `BRANCH_OUTAGES`, as the parity gate passes them; its first argument is a mathspec
checkout, whose `examples/references/pypsa/spine.py` every rung builds on.
`check` converts each one, compares it with `assert_build_equal`, and prints
one line per rung, then each entry of PyPSA's spec that no rung and not
`carbon_management` builds, which no comparison has seen.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import shutil
import sys
import traceback
from pathlib import Path

import yaml

RUNGS = Path(__file__).resolve().parents[3] / 'differential' / 'pypsa' / 'rungs'


class _CapturedError(Exception):
    """Raised from the intercepted `from_spec`, so PyPSA builds no linopy model."""


def _flat(value: object) -> object:
    """*value* with each label that is a pair, a multi-period snapshot ``(2020, 2020-01-01 00:00:00)``, as one string."""
    import pandas as pd

    def label(x: object) -> object:
        return ' '.join(str(part) for part in x) if isinstance(x, tuple) else x

    def paired(values: object) -> bool:
        held = list(values)
        return bool(held) and isinstance(held[0], tuple)

    if isinstance(value, pd.Index):
        return pd.Index([label(x) for x in value], name=value.name) if paired(value) else value
    if isinstance(value, pd.DataFrame):
        flat = {c: value[c].map(label) for c in value.columns if value[c].dtype == object and paired(value[c])}
        return value.assign(**flat)
    if hasattr(value, 'coords'):
        flat = {d: [label(x) for x in value.coords[d].values] for d in value.dims if paired(value.coords[d].values)}
        return value.assign_coords(flat) if flat else value
    return value


def _unbounded_absent(text: str) -> str:
    """*text* with every `*_nom_max` parameter reading a dropped row as absent, as `capture.py` does for four of them.

    A rung leaves a line's or a transformer's `s_nom_max` unbounded, which
    the capture writes as no row, and which PyPSA's spec would refuse.
    """
    spec = yaml.safe_load(text)
    for name, entry in spec['parameters'].items():
        if name.endswith('_nom_max'):
            entry.setdefault('missing', 'absent')
    return yaml.safe_dump(spec, sort_keys=False, width=200)


def _role_dtypes(relation: dict[str, object] | None, dtypes: dict[str, str]) -> dict[str, str]:
    """The `dtype` of each column of *relation* named otherwise than its dimension, `covered: snapshot`."""
    if not relation:
        return {}
    held: dict[str, str] = {}
    for side in ('key', 'values'):
        columns = relation.get(side)
        if isinstance(columns, dict):
            held |= {column: dtypes.get(dim, 'str') for column, dim in columns.items()}
    return held


def _outages(outages: object) -> object:
    """A rung's `BRANCH_OUTAGES` as `create_model` takes them: ``(component, name)`` pairs, a line where it names one."""
    import pandas as pd

    if isinstance(outages, pd.MultiIndex):
        return outages
    return pd.MultiIndex.from_tuples([('Line', name) for name in outages])


def capture(mathspec: Path, out: Path) -> None:
    """Write each rung's spec, tables and scalars to a folder of its own under *out*."""
    import linopy
    import numpy as np
    import polars as pl

    from bench.ab.carbon_management.capture import as_declared, table, with_unbounded_absent

    sys.path[:0] = [str(mathspec / 'examples' / 'references' / 'pypsa'), str(RUNGS)]
    for path in sorted(RUNGS.glob('rung_*.py')):
        got = {}

        def grab(spec, sources, got=got, **_):
            got['spec'], got['sources'] = spec, sources
            raise _CapturedError

        linopy.Model.from_spec = staticmethod(grab)
        rung = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(rung)
        try:
            rung.loader.exec_module(module)
            with contextlib.suppress(_CapturedError):
                asked = dict(getattr(module, 'OPTIMIZE', {}))
                if (outages := getattr(module, 'BRANCH_OUTAGES', None)) is not None:
                    asked['branch_outages'] = _outages(outages)
                module.build().optimize.create_model(**asked)
        except Exception as error:
            print(f'{path.stem:48} not captured: {type(error).__name__}: {str(error).splitlines()[0][:120]}')
            continue
        try:
            folder = out / path.stem / 'sources'
            folder.mkdir(parents=True, exist_ok=True)
            text = _unbounded_absent(with_unbounded_absent(got['spec'].to_yaml()))
            (out / path.stem / 'spec.yaml').write_text(text)
            written = yaml.safe_load(text)
            dtypes = {name: (entry or {}).get('dtype', 'str') for name, entry in written['dimensions'].items()}
            scalars = {}
            for name, value in ((n, _flat(v)) for n, v in got['sources'].items()):
                if isinstance(value, (bool, int, float, np.generic)):
                    scalars[name] = value.item() if isinstance(value, np.generic) else value
                else:
                    columns = dtypes | _role_dtypes(written['relations'].get(name), dtypes)
                    frame = as_declared(table(name, value), columns)
                    objects = [pl.col(c).cast(pl.String) for c, t in frame.schema.items() if t == pl.Object]
                    frame.with_columns(objects).write_parquet(folder / f'{name}.parquet')
            (out / path.stem / 'scalars.json').write_text(json.dumps(scalars) + '\n')
        except Exception as error:
            shutil.rmtree(out / path.stem, ignore_errors=True)
            print(f'{path.stem:48} not written: {type(error).__name__}: {str(error).splitlines()[0][:120]}')
            continue
        print(f'{path.stem:48} captured', flush=True)


def check(out: Path) -> None:
    """Convert and compare each captured rung, then name what nothing builds."""
    from mathspec import to_spec

    import specsolve as sps
    import specsolve.testing as spt
    from bench.ab.carbon_management_unified.convert import captured, unified_columns, unified_sources, unified_spec

    def checked(spec: dict[str, object], sources: dict[str, object]) -> tuple[str, set[str], set[str]]:
        old = to_spec(spec).expand('piecewise')
        every = set(old.program.variables) | set(old.program.constraints)
        with sps.build(old, sources) as model:
            built = model._standing('to count')
            rows = {n for n, h in (*built.variables.items(), *built.constraints.items()) if h.height}
        unified, plan = unified_spec(spec)
        new = to_spec(unified).expand('piecewise')
        try:
            spt.assert_build_equal(
                old,
                new,
                sources,
                columns=unified_columns(plan),
                after_sources=lambda s: unified_sources(spec, sps.tidy(old, s), plan),
                samples=0,
            )
        except AssertionError as differs:
            return 'DIFFERS ' + ' | '.join(str(differs).splitlines()[1:4]), rows, every
        return 'same LP', rows, every

    seen: set[str] = set()
    every: set[str] = set()
    for folder in sorted(p for p in out.iterdir() if (p / 'spec.yaml').exists()):
        spec = yaml.safe_load((folder / 'spec.yaml').read_text())
        sources: dict[str, object] = {p.stem: str(p) for p in sorted((folder / 'sources').glob('*.parquet'))}
        sources |= json.loads((folder / 'scalars.json').read_text())
        try:
            verdict, rows, entries = checked(spec, sources)
            seen |= rows
            every |= entries
        except Exception as error:
            verdict = f'ERROR {type(error).__name__}: {str(error).splitlines()[0][:200]}'
            traceback.print_exc(file=sys.stderr)
        print(f'{folder.name:48} {verdict}', flush=True)
    verdict, rows, entries = checked(*captured())
    print(f'{"carbon_management":48} {verdict}', flush=True)
    seen |= rows
    every |= entries
    unseen = sorted(every - seen)
    print(f'\n{len(every) - len(unseen)} of {len(every)} variables and constraints build a row on some network')
    for name in unseen:
        print(f'  unseen: {name}')


if __name__ == '__main__':
    if sys.argv[1] == 'capture':
        capture(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        check(Path(sys.argv[2]))
