# About

Why specsolve exists and what it will not become. Nothing here is needed to
run a model.

## Why

An optimisation model usually arrives as Python that *builds* math, so a diff
shows scaffolding rather than constraints.

specsolve makes the math the artifact: a YAML file of variables, constraints
and objective, checked before any data exists, and reviewable by someone who
knows only the math.

## What it will not become

A Python API that builds math. The model stays a file, so specsolve refuses a
mistake in it before any data is read, and the test suite builds the same file
a second time in linopy.
[What mathspec refuses](https://mathspec.readthedocs.io/en/latest/about/limits/#what-mathspec-refuses)
lists what a file cannot say, and what to write instead.

## More

| | |
|---|---|
| [Coming from linopy](linopy.md) | the same model in linopy and in specsolve, and what maps to what |
| [Benchmarks](benchmarks.md) | what a build costs against four other ways of writing the same model |
| [Prior art and credit](prior-art.md) | the work this is derived from, and how to cite it |
