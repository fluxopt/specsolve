# Prior art and credit

The projects specsolve is derived from, and how to cite them.

**[Calliope](https://github.com/calliope-project/calliope) (Apache-2.0) is
where the YAML you write comes from.**
[mathspec's history](https://mathspec.readthedocs.io/en/latest/about/history/) says how its
math files became a language that several tools read. A Calliope model does not
load here.

**[linopy](https://github.com/PyPSA/linopy) (MIT) is the vocabulary, the check
and the denominator.** Where a concept is already theirs, we copy the spelling.
Every language feature is differentially tested against a linopy build, and
the [benchmarks](benchmarks.md) measure specsolve against it.
[Coming from linopy](linopy.md) maps one to the other. The ported models in
[the gallery](../examples/index.md) and their reference optima are **PyPSA**'s.

No code from any of them is vendored, so none of this is a licence obligation.
Neither project has reviewed this one, and mistakes in the comparisons above
are ours.

If you cite this project, cite the two it is built on:

```bibtex
@article{Pfenninger2018,
  doi = {10.21105/joss.00825}, year = {2018}, publisher = {The Open Journal},
  volume = {3}, number = {29}, pages = {825},
  author = {Stefan Pfenninger and Bryn Pickering},
  title = {Calliope: a multi-scale energy systems modelling framework},
  journal = {Journal of Open Source Software}
}

@article{Hofmann2023,
  doi = {10.21105/joss.04823}, year = {2023}, publisher = {The Open Journal},
  volume = {8}, number = {84}, pages = {4823},
  author = {Fabian Hofmann},
  title = {Linopy: Linear optimization with n-dimensional labeled variables},
  journal = {Journal of Open Source Software}
}
```
