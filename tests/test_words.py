"""One word per meaning: the words the glossary does not use stay out of specsolve's prose and names.

The tables of words not used end ``docs/reference/glossary.md`` and stand under ARCHITECTURE's Internal names,
and this module reads them there. Prose is a docstring, comment or string in ``src/`` and ``tests/``, and a page
under ``docs/`` or at the top of the tree, outside code and generated blocks;
a word matches whole, in any case, plural included. A name is one ``src/`` defines, split at ``_`` and capitals,
so ``slot_index``, ``SlotIndex`` and ``LPSlot`` all use ``slot``.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

#: Each page with a table of words not used, and the heading above it.
TABLES = (
    (ROOT / 'docs' / 'reference' / 'glossary.md', '## Words this project does not use'),
    (ROOT / 'docs' / 'development' / 'architecture.md', '### Words the code does not use'),
)


def _instead() -> dict[str, str]:
    """``{word: what to write}`` off each table of words not used, plurals included."""
    rows = []
    for page, heading in TABLES:
        section = re.split(r'^#{2,3} ', page.read_text().split(heading, 1)[1], flags=re.MULTILINE)[0]
        found = re.findall(r'^\| (`.+?) \| (.+?) \|$', section, re.MULTILINE)
        assert found, f'{page.name} has its table of words not used under {heading!r}'
        rows += found
    instead = {}
    for words, write in rows:
        for word in re.findall(r'`([^`]+)`', words):
            instead[word] = write
            if not word.endswith(('s', 'ed', 'ing')) and ' ' not in word:
                instead[f'{word}s'] = write
    return instead


#: Word → what to write instead, as the glossary's table gives it.
INSTEAD = _instead()

#: Files that keep a word in another sense: a dtype declaration, a constraint's sides, the MPS keyword ``rhs``.
KEPT = {
    'AGENTS.md': {'walked'},
    'docs/examples/pypsa_linearized_uc.md': {'declaration'},
    'docs/examples/pypsa_min_up_down.md': {'declaration'},
    'docs/examples/pypsa_spill.md': {'declaration'},
    'src/specsolve/_engine/assembly.py': {'lhs', 'rhs', 'owned'},
    'src/specsolve/_engine/queries.py': {'frame'},
    'src/specsolve/_engine/readback.py': {'frame'},
    'src/specsolve/_sinks/gurobi.py': {'owned'},
    'src/specsolve/_sinks/writers.py': {'rhs', 'owned'},
    'tests/fuzz/run.py': {'lhs', 'rhs'},
    'tests/internals/engine/test_queries.py': {'dim'},
    'tests/test_label_coords.py': {'dims'},
    'tests/test_missing.py': {'declarations'},
    'tests/test_objective.py': {'dims'},
    'tests/test_position_of_dim.py': {'dims'},
    'tests/test_readers.py': {'lowers'},
    'tests/test_sos.py': {'dim'},
    'tests/test_written_files.py': {'rhs'},
}

#: Uses left in another sense, such as a dtype declaration.
#: A ratchet: lower it in the PR that lowers the count.
CEILING = {
    'declaration': 3,
    'declarations': 1,
    'dim': 1,
    'dims': 4,
    'lhs': 2,
    'rhs': 5,
    'walked': 1,
}

#: Names left in another sense, or not yet renamed. A ratchet, as `CEILING` is.
NAME_CEILING = {
    'frame': 3,
    'lhs': 2,
    'owned': 3,
    'rhs': 2,
}

#: Words a name keeps: ``dims`` is mathspec's own attribute and key.
NAMES_KEPT = frozenset({'dim', 'dims'})

#: Pages that are generated, or that quote the retired words to retire them.
SKIPPED = ('CHANGELOG.md', 'docs/examples/pypsa_ladder', '.claude/', 'tests/test_words.py')

_NOT_CODE_BEFORE = r'(?<![.\'"\w-])'
_NOT_CODE_AFTER = r'(?![\w-]|\s*[:=(\'"\]])'
_WORD = re.compile(
    '|'.join(_NOT_CODE_BEFORE + re.escape(word) + _NOT_CODE_AFTER for word in sorted(INSTEAD, key=len, reverse=True)),
    re.IGNORECASE,
)
_CODE = re.compile(r'``.*?``|`[^`\n]*`|\*[A-Za-z_]\w*\*|\]\([^)]*\)|<!--.*?-->', re.DOTALL)
_FENCE = re.compile(r'^(```|~~~).*?^\1', re.MULTILINE | re.DOTALL)
_GENERATED = re.compile(r'<!-- (\w+):begin -->.*?<!-- \1:end -->', re.DOTALL)


def _blanked(text: str, pattern: re.Pattern[str]) -> str:
    """*text* with every match of *pattern* blanked, newlines kept, so a line number still lands."""
    return pattern.sub(lambda m: re.sub(r'[^\n]', ' ', m.group()), text)


def _spec_text_at(source: str) -> set[tuple[int, int]]:
    """Where each spec written as YAML text starts: the names in it are a model's, so they are code, not prose."""
    return {
        (node.args[0].lineno, node.args[0].col_offset)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == 'spec_mapping'
        and node.args
        and isinstance(node.args[0], ast.Constant)
    }


def _python_prose(path: Path) -> list[tuple[int, str]]:
    """``(line, text)`` for every string and comment of *path* but a spec's YAML: the parts a reader reads as prose."""
    found = []
    source = path.read_text()
    specs = _spec_text_at(source)
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.start in specs:
            continue
        if token.type in {tokenize.STRING, tokenize.COMMENT, getattr(tokenize, 'FSTRING_MIDDLE', -1)}:
            text = _blanked(token.string, _CODE)
            found += [(token.start[0] + i, line) for i, line in enumerate(text.splitlines())]
    return found


def _markdown_prose(path: Path) -> list[tuple[int, str]]:
    """``(line, text)`` for *path* with fences, generated blocks and code spans blanked."""
    text = path.read_text()
    for pattern in (_GENERATED, _FENCE, _CODE):
        text = _blanked(text, pattern)
    return list(enumerate(text.splitlines(), start=1))


_READ_AS = {'.py': _python_prose, '.md': _markdown_prose}


def _prose() -> list[tuple[str, int, str]]:
    """``(path, line, text)`` for the prose of every file the rule covers."""
    paths = [
        *(ROOT / 'src').rglob('*.py'),
        *(ROOT / 'tests').rglob('*.py'),
        *(ROOT / 'docs').rglob('*.md'),
        *ROOT.glob('*.md'),
    ]
    found = []
    for path in sorted(paths):
        name = path.relative_to(ROOT).as_posix()
        if name.startswith(SKIPPED):
            continue
        found += [(name, number, line) for number, line in _READ_AS[path.suffix](path)]
    return found


def _uses() -> dict[str, list[str]]:
    """Every retired word in prose, as ``path:line`` per word."""
    uses: dict[str, list[str]] = {}
    for name, number, line in _prose():
        for match in _WORD.finditer(line):
            uses.setdefault(match.group().lower(), []).append(f'{name}:{number}')
    return uses


def _defined(tree: ast.AST) -> list[tuple[int, str]]:
    """``(line, name)`` for each name *tree* defines; a name it only reads was chosen by polars or mathspec."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.append((node.lineno, node.name))
        elif isinstance(node, ast.arg):
            found.append((node.lineno, node.arg))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            found.append((node.lineno, node.id))
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            found.append((node.lineno, node.attr))
        elif isinstance(node, ast.ExceptHandler) and node.name:
            found.append((node.lineno, node.name))
    return found


def _name_uses() -> dict[str, list[str]]:
    """Every retired word in a name ``src/`` defines, as ``path:line name`` per word."""
    retired = {word: f'_{word.replace(" ", "_")}_' for word in INSTEAD if word not in NAMES_KEPT}
    uses: dict[str, list[str]] = {}
    for path in sorted((ROOT / 'src').rglob('*.py')):
        where = path.relative_to(ROOT).as_posix()
        for number, name in _defined(ast.parse(path.read_text())):
            parts = '_' + re.sub(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])', '_', name).lower().strip('_') + '_'
            for word, padded in retired.items():
                if padded in parts:
                    uses.setdefault(word, []).append(f'{where}:{number} {name}')
    return uses


class TestOneWordPerMeaning:
    @pytest.mark.parametrize('uses', [_uses, _name_uses], ids=['in-prose', 'in-a-name-src-defines'])
    def test_a_retired_word_is_written_as_its_replacement(self, uses) -> None:
        found = sorted(
            f'  {word!r} → {INSTEAD[word]}: {where}'
            for word, wheres in uses().items()
            for where in wheres
            if word not in KEPT.get(where.split(':')[0], ())
        )
        assert not found, 'a word the glossary does not use — write its replacement:\n' + '\n'.join(found)

    def test_a_retired_word_is_not_written_where_its_replacement_is_meant(self) -> None:
        """A word over its ceiling is a new use; the message names the word to write instead."""
        uses = _uses()
        over = {word: found for word, found in uses.items() if len(found) > CEILING.get(word, 0)}
        assert not over, 'prose uses a word the glossary does not use — write its replacement:\n' + '\n'.join(
            f'  {word!r} → {INSTEAD[word]} ({len(found)} uses, ceiling {CEILING.get(word, 0)}): {", ".join(found)}'
            for word, found in sorted(over.items())
        )

    def test_each_ceiling_is_the_count_left_in_the_tree(self) -> None:
        """Below its ceiling a word left headroom for a new use, so the ceiling comes down with the count."""
        counts = {word: len(found) for word, found in _uses().items()}
        stale = {
            word: (ceiling, counts.get(word, 0)) for word, ceiling in CEILING.items() if counts.get(word, 0) != ceiling
        }
        assert not stale, 'set each ceiling to the count the tree holds: ' + ', '.join(
            f'{word!r} {ceiling} → {count}' for word, (ceiling, count) in sorted(stale.items())
        )

    def test_a_name_does_not_use_a_retired_word(self) -> None:
        """A name over its word's ceiling is a new use; the message names the word to write instead."""
        uses = _name_uses()
        over = {word: found for word, found in uses.items() if len(found) > NAME_CEILING.get(word, 0)}
        assert not over, 'a name uses a word the glossary does not use — name it with the replacement:\n' + '\n'.join(
            f'  {word!r} → {INSTEAD[word]} ({len(found)} uses, ceiling {NAME_CEILING.get(word, 0)}): {", ".join(found)}'
            for word, found in sorted(over.items())
        )

    def test_each_name_ceiling_is_the_count_left_in_the_tree(self) -> None:
        """Below its ceiling a word left headroom for a new name, so the ceiling comes down with the count."""
        counts = {word: len(found) for word, found in _name_uses().items()}
        stale = {
            word: (ceiling, counts.get(word, 0))
            for word, ceiling in NAME_CEILING.items()
            if counts.get(word, 0) != ceiling
        }
        assert not stale, 'set each name ceiling to the count the tree holds: ' + ', '.join(
            f'{word!r} {ceiling} → {count}' for word, (ceiling, count) in sorted(stale.items())
        )
