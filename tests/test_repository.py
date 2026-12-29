"""The files around the package that a release, a workflow or a merge reads: the changelog, the workflows, the
pixi tasks, the version pins, and every tracked file's freedom from conflict markers.
"""

from __future__ import annotations

import contextlib
import re
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml

from tools.changelog import LEGACY, PATH, RELEASE, ChangelogError, missing_line, notes, order, pending, sections
from tools.labels import area_fault

REPO = Path(__file__).resolve().parent.parent
WORKFLOWS = sorted((REPO / '.github' / 'workflows').glob('*.y*ml'))
PYPROJECT = tomllib.loads((REPO / 'pyproject.toml').read_text())

PREAMBLE = '# Changelog\n\nProse the tool never reads.\n\n'
HISTORY = '## [0.0.1-alpha.357](https://example.org/compare) (2026-09-25)\n\n* an old line\n'
TAGS = {'v0.0.1-alpha.356', 'v0.0.1-alpha.357'}
URL = 'https://example.org'


def changelog(*blocks: str) -> str:
    return PREAMBLE + ''.join(blocks) + HISTORY


BASE = changelog('## Upcoming version\n\n- an earlier line\n\n')

#: A marker git writes, anchored at the start of a line; the trailing space spares a markdown `=======` rule.
MARKER = re.compile(r'^(<<<<<<< |>>>>>>> |=======$)', re.MULTILINE)

#: A floor as `[project.dependencies]` writes it: `name>=floor`, `,!=version` exclusions, an optional `,<ceiling`.
FLOOR = re.compile(r'^([A-Za-z0-9._-]+)>=([0-9][0-9a-zA-Z.]*)(?:,!=[0-9][0-9a-zA-Z.]*)*(?:,<([0-9][0-9a-zA-Z.]*))?$')


class TestTheReleaseAHeadingAsksFor:
    @pytest.mark.parametrize(
        ('text', 'tags', 'expected'),
        [
            pytest.param(changelog('## Upcoming version\n\n- a line\n\n'), TAGS, None, id='upcoming-only'),
            pytest.param(changelog(), TAGS, None, id='nothing-above-the-history'),
            pytest.param(changelog('## 0.1.0 (2026-10-01)\n\n- a line\n\n'), TAGS, '0.1.0', id='a-new-release'),
            pytest.param(
                changelog('## Upcoming version\n\n## 0.1.0 (2026-10-01)\n\n- a line\n\n'),
                TAGS,
                '0.1.0',
                id='a-new-release-under-an-empty-upcoming',
            ),
            pytest.param(
                changelog('## 0.1.0rc1 (2026-10-01)\n\n- a line\n\n'), TAGS, '0.1.0rc1', id='a-release-candidate'
            ),
            pytest.param(
                changelog('## 0.1.0 (2026-10-01)\n\n- a line\n\n'),
                TAGS | {'v0.1.0'},
                None,
                id='a-release-already-tagged',
            ),
            pytest.param(
                changelog('## 0.1.1 (2026-10-02)\n\n- b\n\n## 0.1.0 (2026-10-01)\n\n- a\n\n'),
                TAGS | {'v0.1.0'},
                '0.1.1',
                id='the-next-release-above-a-tagged-one',
            ),
        ],
    )
    def test_the_first_untagged_release_heading_is_the_release(self, text, tags, expected):
        assert pending(text, tags) == expected

    @pytest.mark.parametrize(
        ('text', 'tags', 'message'),
        [
            pytest.param(
                changelog('## Unreleased\n\n- a line\n\n'), TAGS, 'neither "## Upcoming version"', id='another-name'
            ),
            pytest.param(changelog('## v0.1.0 (2026-10-01)\n\n- a\n\n'), TAGS, 'neither', id='a-v-before-the-version'),
            pytest.param(changelog('## 0.1 (2026-10-01)\n\n- a\n\n'), TAGS, 'neither', id='two-parts'),
            pytest.param(changelog('## 0.1.0-alpha.1 (2026-10-01)\n\n- a\n\n'), TAGS, 'neither', id='a-semver-pre'),
            pytest.param(changelog('## 0.1.0\n\n- a\n\n'), TAGS, 'neither', id='no-date'),
            pytest.param(
                changelog('## 0.1.0 (2026-13-01)\n\n- a\n\n'), TAGS, 'not a day', id='a-date-that-is-not-a-day'
            ),
            pytest.param(changelog('## 0.1.0 (2026-10-01)\n\n'), TAGS, 'nothing under it', id='no-notes'),
            pytest.param(
                changelog('## 0.0.1a3 (2026-10-01)\n\n- a\n\n'), TAGS, 'not newer than', id='older-than-the-latest-tag'
            ),
            pytest.param(
                changelog('## 0.0.1a357 (2026-10-01)\n\n- a\n\n'),
                TAGS,
                'not newer than the latest tag, v0.0.1-alpha.357',
                id='the-latest-tag-in-the-other-spelling',
            ),
            pytest.param(
                changelog('## Upcoming version\n\n## Upcoming version\n\n'), TAGS, 'two "## Upcoming version"', id='two'
            ),
            pytest.param(PREAMBLE + '## Upcoming version\n\n- a\n', TAGS, 'no release heading', id='no-release-at-all'),
            pytest.param(
                changelog(), {'v0.0.1-alpha.356'}, 'release-please heading with no tag', id='untagged-history'
            ),
        ],
    )
    def test_a_heading_the_workflow_cannot_release_is_refused(self, text, tags, message):
        with pytest.raises(ChangelogError, match=re.escape(message)):
            pending(text, tags)

    @pytest.mark.parametrize(
        ('section', 'refused'),
        [
            pytest.param(
                f'- feat!: specsolve requires mathspec 0.5.0a2 ([notes]({URL})) ([#1]({URL}))', False, id='links'
            ),
            pytest.param('- feat!: specsolve requires mathspec 0.5.0a2', False, id='the-version-alone'),
            pytest.param(
                f'- feat!: specsolve requires mathspec 0.4.0, where a file names a condition ([#1]({URL}))',
                True,
                id='what-the-language-does',
            ),
            pytest.param(
                f'- feat!: specsolve requires mathspec 0.2.0 and uses its words ([#1]({URL}))',
                True,
                id='without-a-comma',
            ),
            pytest.param(
                'specsolve requires mathspec 0.4.0. No import breaks.', False, id='prose-of-the-release-notes'
            ),
        ],
    )
    @pytest.mark.parametrize('heading', ['Upcoming version', '0.1.0 (2026-10-01)'], ids=['upcoming', 'a-new-release'])
    def test_a_mathspec_bump_says_its_version_and_links_the_rest(self, heading, section, refused):
        """What a version of mathspec changes is in mathspec's own changelog."""
        text = changelog(f'## {heading}\n\n{section}\n\n')
        with pytest.raises(ChangelogError, match="mathspec's own notes") if refused else contextlib.nullcontext():
            pending(text, TAGS)

    def test_a_bump_in_a_tagged_release_is_history(self):
        text = changelog('## 0.1.0 (2026-10-01)\n\n- requires mathspec 0.2.0 and uses its words\n\n')
        assert pending(text, TAGS | {'v0.1.0'}) is None, 'the notes of a published release stay as they were'

    @pytest.mark.parametrize(
        ('smaller', 'larger'),
        [
            pytest.param('v0.0.1-alpha.9', 'v0.0.1-alpha.10', id='the-alpha-counter-as-a-number'),
            pytest.param('v0.0.1-alpha.357', 'v0.0.1a358', id='both-spellings-of-an-alpha'),
            pytest.param('v0.1.0a1', 'v0.1.0b1', id='alpha-before-beta'),
            pytest.param('v0.1.0rc2', 'v0.1.0', id='a-candidate-before-the-release'),
            pytest.param('v0.9.0', 'v0.10.0', id='a-part-as-a-number'),
        ],
    )
    def test_tags_order_as_versions(self, smaller, larger):
        assert order(smaller) < order(larger)

    def test_a_tag_that_is_not_a_version_is_ignored(self):
        assert order('docs-snapshot') is None, 'a stray tag neither blocks nor pins a release'

    def test_the_notes_are_the_section_as_written(self):
        text = changelog('## 0.1.0 (2026-10-01)\n\n### Features\n\n- a line\n\n')
        assert notes(text, '0.1.0') == '### Features\n\n- a line\n', 'the release notes are the text under the heading'
        with pytest.raises(ChangelogError, match=re.escape('no "## 0.2.0 (date)" heading')):
            notes(changelog(), '0.2.0')

    def test_the_repository_changelog_is_one_the_workflow_can_read(self):
        """The workflow reads this file on every push to main, and a release PR puts a new heading on top of it."""
        text = PATH.read_text()
        history = {f'v{m["version"]}' for s in sections(text) if (m := LEGACY.fullmatch(s.heading))}
        assert history, 'the release-please history is still in the file'
        headings = {m['version'] for s in sections(text) if (m := RELEASE.fullmatch(s.heading))}
        released = pending(text, history)
        assert released is None or released in headings, 'the workflow releases nothing, or a version the file names'

    @pytest.mark.parametrize(
        ('title', 'text', 'owes'),
        [
            pytest.param(
                'feat(language): a new thing',
                changelog('## Upcoming version\n\n- an earlier line\n- this PR\n\n'),
                False,
                id='a-feat-that-adds-its-line',
            ),
            pytest.param('feat(language): a new thing', BASE, True, id='a-feat-that-adds-none'),
            pytest.param('fix: a bug', BASE, True, id='a-fix-that-adds-none'),
            pytest.param('docs: a page', BASE, True, id='a-docs-pr-that-adds-none'),
            pytest.param('revert: a change', BASE, True, id='a-revert-that-adds-none'),
            pytest.param('chore: a tidy', BASE, False, id='a-chore-owes-none'),
            pytest.param('ci: a workflow', BASE, False, id='a-ci-pr-owes-none'),
            pytest.param('test: a case', BASE, False, id='a-test-pr-owes-none'),
            pytest.param(
                'feat: a new thing',
                changelog('## Upcoming version\n\n- an earlier line, reworded\n\n'),
                False,
                id='a-reworded-line-counts',
            ),
            pytest.param(
                'feat: a new thing',
                changelog('## 0.1.0 (2026-10-01)\n\n- an earlier line\n- this PR\n\n'),
                True,
                id='a-line-outside-upcoming-does-not-count',
            ),
        ],
    )
    def test_a_pr_a_changelog_reader_wants_to_hear_about_adds_a_line(self, title, text, owes):
        reason = missing_line(title, text, BASE)
        assert (reason is not None) == owes
        if owes:
            assert 'under "## Upcoming version"' in reason, 'the message says where the line goes'
            assert 'the label "no changelog"' in reason, 'and how a PR that owes none says so'


ENGINE = {'name': 'area:engine', 'description': 'Lowering and the executor'}
API = {'name': 'area:api', 'description': 'Entry points and sweeps'}
GUESSED = {'name': 'area:sweep', 'description': None}
OTHER = {'name': 'dependencies', 'description': None}


class TestTheAreaLabelAPrOwes:
    @pytest.mark.parametrize(
        ('labels', 'files', 'says'),
        [
            pytest.param([ENGINE], ['src/specsolve/_api.py'], None, id='the-package-with-one-area'),
            pytest.param(
                [], ['docs/index.md', 'src/specsolve/_api.py'], 'has no area label', id='the-package-with-none'
            ),
            pytest.param([OTHER], ['src/specsolve/_api.py'], 'has no area label', id='another-label-is-not-an-area'),
            pytest.param([], ['tools/labels.py', 'tests/test_src/a.py'], None, id='outside-the-package-with-none'),
            pytest.param([API], ['docs/index.md'], None, id='outside-the-package-with-one'),
            pytest.param([ENGINE, API], ['docs/index.md'], '"area:engine", "area:api"', id='two-areas'),
            pytest.param([GUESSED], ['docs/index.md'], '"area:sweep" has no description', id='a-guessed-area'),
            pytest.param(
                [ENGINE, GUESSED], ['src/a.py'], '"area:sweep" has no description', id='a-guess-beside-an-area'
            ),
        ],
    )
    def test_a_pr_that_changes_the_package_has_one_area_the_labels_page_defines(self, labels, files, says):
        fault = area_fault(labels, files)
        if says is None:
            assert fault is None, 'the labels fit the files, so nothing is refused'
        else:
            assert fault is not None, 'the labels do not fit the files, so the check refuses the PR'
            assert says in fault, 'the message names what is wrong with the labels'


class TestTheWorkflowsAndTheTasks:
    @pytest.mark.parametrize('workflow', WORKFLOWS, ids=lambda w: w.name)
    def test_every_workflow_parses_names_real_files_and_no_fork_reaches_a_runner_we_own(self, workflow: Path) -> None:
        """GitHub reads an unparsable workflow as one with no triggers, and a self-hosted runner a fork fires is a shell."""
        text = workflow.read_text()
        try:
            yaml.safe_load(text)
        except yaml.YAMLError as error:
            pytest.fail(f'GitHub cannot read {workflow.name}, so none of its triggers fire:\n{error}')

        missing = []
        for token in text.split():
            token = token.strip('\'"`,')
            if token.startswith(('examples/', 'tests/', 'src/', 'docs/', 'tools/', 'bench/')):
                hits = list(REPO.glob(token)) if any(c in token for c in '*?[') else [REPO / token]
                missing += [token] if not any(path.exists() for path in hits) else []
        assert not missing, f'{workflow.name} names {missing}, which do not exist, so a step reading them reads nothing'

        if any(marker in text for marker in ('self-hosted', 'BENCH_RUNNER')):
            triggers = re.search(r'^on:(.*?)^[a-z]', text, re.DOTALL | re.MULTILINE)
            fired_by = [
                trigger
                for trigger in ('pull_request', 'pull_request_target')
                if triggers and re.search(rf'^\s+{trigger}\s*:', triggers.group(1), re.MULTILINE)
            ]
            assert not fired_by, (
                f'{workflow.name} runs on a machine we own and can be fired from a fork by {fired_by}; '
                f'keep it to workflow_dispatch and schedule'
            )

    def test_the_sweep_matrix_covers_every_shard_it_divides_the_space_into(self) -> None:
        """A leg missing from the matrix is a slice of the sweep nobody runs."""
        matrix = re.search(r'shard:\s*\[([^\]]*)\]', (REPO / '.github' / 'workflows' / 'sweep.yml').read_text())
        assert matrix, 'sweep.yml names no `shard:` matrix — the job takes one leg per shard'
        legs = [leg.strip().strip('\'"') for leg in matrix[1].split(',') if leg.strip()]
        divisors = {leg.partition('/')[2] for leg in legs}
        assert len(divisors) == 1, f'the legs {legs} divide the sweep into different numbers of shards'
        n = int(divisors.pop())
        assert sorted(legs) == sorted(f'{i}/{n}' for i in range(n)), f'sweep.yml runs {legs}, not every shard of {n}'

    def test_a_task_wrapped_across_lines_is_still_one_command(self) -> None:
        """A pixi task's ``cmd`` is a shell script, so a line that ends inside an argument list drops the rest."""
        pixi = PYPROJECT['tool']['pixi']
        tables = [pixi.get('tasks', {})] + [f.get('tasks', {}) for f in pixi.get('feature', {}).values()]
        dangling = {}
        for table in tables:
            for name, body in table.items():
                cmd = body if isinstance(body, str) else body.get('cmd', '')
                lines = [line.strip() for line in cmd.strip().splitlines() if line.strip()]
                wrapped = [line for line in lines[:-1] if not line.endswith(('&&', '||', '|', '\\', '(', '{', ';'))]
                if wrapped:
                    dangling[name] = wrapped
        assert not dangling, (
            f'{dangling} wrap onto the next line, and pixi runs each line as its own command — end the line with '
            f'`\\` to wrap it, or with `&&` to mean a second command'
        )


class TestTheVersionsWrittenTwice:
    def test_ruff_is_the_same_version_in_ci_and_in_the_hook(self):
        """Dependabot bumps the two in separate PRs; a skew is fixed by landing the other one."""
        pins = [spec for spec in PYPROJECT['dependency-groups']['dev'] if spec.startswith('ruff==')]
        assert len(pins) == 1, f'expected exactly one `ruff==` pin in the dev group, found {pins}'
        hook = re.search(r'ruff-pre-commit\s*\n\s*rev:\s*(\S+)', (REPO / '.pre-commit-config.yaml').read_text())
        assert hook is not None, 'no `rev:` found for the ruff-pre-commit repo'
        assert pins[0].removeprefix('ruff==') == hook[1].removeprefix('v'), 'the hook and CI disagree on formatting'

    def test_the_floors_environment_pins_every_declared_lower_bound_and_mathspec_is_capped(self):
        """The `floors` environment proves each declared floor, and a release installs with the mathspec it had."""
        declared = PYPROJECT['project']['dependencies']
        unparsed = [spec for spec in declared if not FLOOR.match(spec)]
        assert not unparsed, f'{unparsed} has no floor for the `floors` environment to pin; teach FLOOR the shape'
        floors = {m[1]: m[2] for spec in declared if (m := FLOOR.match(spec))}
        ceilings = {m[1]: m[3] for spec in declared if (m := FLOOR.match(spec)) and m[3]}

        pixi = PYPROJECT['tool']['pixi']
        pinned = pixi['feature']['floors']['pypi-dependencies']
        commits = {name: spec for name, spec in pinned.items() if isinstance(spec, dict) and 'git' in spec}
        default = {n: s for n, s in pixi['pypi-dependencies'].items() if isinstance(s, dict) and 'git' in s}
        assert default == commits, 'a dependency followed ahead of its release has one commit in both environments'

        released = {n: s for n, s in pinned.items() if isinstance(s, str) and n not in {'pytest', 'pytest-xdist'}}
        assert released == {name: f'=={floor}' for name, floor in floors.items() if name not in commits}, (
            f'the `floors` environment pins {released}, and `[project.dependencies]` declares {floors}: '
            f'both directions, so a dependency added without a pin fails too'
        )

        major, minor = floors['mathspec'].split('.')[:2]
        assert ceilings.get('mathspec') == f'{major}.{int(minor) + 1}', (
            'mathspec raises its minor version on a break, so its ceiling is the next minor above its floor'
        )


class TestMergeMarkers:
    def test_no_tracked_file_carries_a_conflict_marker(self) -> None:
        """A file nothing reads carries markers through a merge unnoticed."""
        listed = subprocess.run(['git', 'ls-files', '-z'], cwd=REPO, capture_output=True, text=True, check=True).stdout
        found = []
        for path in (REPO / name for name in listed.split('\0') if name):
            try:
                text = path.read_text() if path != Path(__file__) else ''
            except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
                continue
            if marker := MARKER.search(text):
                found.append(f'{path.relative_to(REPO)}:{text[: marker.start()].count(chr(10)) + 1}')
        assert not found, f'conflict markers at {found}'
