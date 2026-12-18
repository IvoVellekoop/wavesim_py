# Contributing to WaveSim

Thank you for contributing! For questions and larger changes, please contact the
development team through the [GitHub issue tracker](https://github.com/IvoVellekoop/wavesim_py/issues)
or the [WaveSim forum](https://www.wavesim.org/).

## Development

See the [development guide](https://wavesim.readthedocs.io/en/latest/development.html)
for environment setup, tests, formatting, and documentation builds.

Add or update tests for changes in behavior. With the `dev` extra installed, run:

```shell
uv run pytest tests
```

GPU tests require a compatible GPU and are skipped when none is available. The
GitHub Actions test jobs run without a GPU.

## Documentation

Update documentation when relevant. The root `README.md` is generated from
`docs/source/readme.rst`; do not edit the generated file directly. After changing
its source, regenerate it from the repository root with the `docs` and `dev`
extras installed:

```shell
uv run sphinx-build -b markdown docs/source docs/_build/markdown
```

Include the generated `README.md` changes in your pull request.

## Pull requests

Submit changes in a pull request and describe what changed and how you tested it.
GitHub Actions checks tests, formatting, documentation, and package builds;
review the results and address failures. The development team reviews contributions.
