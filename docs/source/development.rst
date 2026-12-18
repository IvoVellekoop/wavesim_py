.. _section-development:

WaveSim Development
==============================================

Running the tests and examples
--------------------------------------------------
To download the source code, including tests and examples, clone the repository from GitHub :cite:`wavesim_py` and use any PEP 621-compatible package manater to create a virtual environment and install all dependencies. The examples below also install the package in editable mode, so that the tests and examples use the current version of the code rather than a version installed from PyPi.

For `uv`

.. code-block:: shell

    git clone https://github.com/IvoVellekoop/wavesim_py
    cd wavesim_py
    uv venv
    uv sync --all-extras
    uv run pytest tests

uv installs the `wavesim` package in editable mode. This means that changes in the source code of the package are automatically seen by the tests and the examples. However, in this mode the package metadata is not updated automatically. If you change `pyproject.toml`, make sure to run `uv build` to update the metadata.
In PyCharm, open the project. You should have wavesim_py as root, and `examples, tests, src`, etc. as subfolders.
Select `Add new interpreter...` --> `Add local interpreter...`--> Generate New, `Type: uv`.

GitHub Actions runs the test suite on Linux with Python 3.11 and 3.13, and on Windows
with Python 3.11, on pushes and pull requests. These jobs run without a GPU, so
GPU-specific cases are skipped; GPU tests still need to be run on a compatible machine.

The examples are located in the ``examples`` directory. Note that a lot of functionality is also demonstrated in the automatic tests located in the ``tests`` directory. As an alternative to downloading the source code, the samples can also be copied directly from the example gallery on the documentation website :cite:`readthedocs_WaveSim`.

Formatting
--------------------------------------------------

GitHub Actions checks Python formatting with Black. To format changed Python files before
each local commit, install pre-commit and its Git hook:

.. code-block:: shell

    uv tool install pre-commit
    pre-commit install

If Black changes a file, review and stage the changes before committing again.

Dependency updates
--------------------------------------------------

Dependabot checks Python dependencies and GitHub Actions weekly and proposes updates
as pull requests. Review the changes and CI results before merging. The uv lockfile is
not tracked, so updates that already satisfy the declared dependency ranges may not
produce a pull request.

Publishing releases
--------------------------------------------------

GitHub Actions builds and checks the source distribution and wheel on pushes and pull requests,
and verifies that the wheel installs and imports in a clean environment.
Publishing a GitHub release also runs the CPU tests before uploading the distributions:
prereleases go to TestPyPI, and final releases go to PyPI. The release tag must match the
version in ``pyproject.toml``, optionally prefixed with ``v``, and a prerelease must use a
prerelease version.

Publishing requires trusted publishers configured separately on PyPI and TestPyPI for the
``IvoVellekoop/wavesim_py`` repository and the ``publish.yml`` workflow. Configure their
GitHub environment names as ``pypi`` and ``testpypi``, respectively. The matching GitHub
environments can also be protected with deployment approval rules.


Building the documentation
--------------------------------------------------

GitHub Actions builds the HTML documentation on pushes and pull requests and makes it
available as a workflow artifact. It also checks that ``README.md`` matches the generated
Markdown. Read the Docs publishes the documentation for its configured versions.

.. only:: html or markdown

    The html, and pdf versions of the documentation, as well as the ``README.md`` file in the root directory of the repository, are automatically generated from the docstrings in the source code and reStructuredText source files in the repository.

.. only:: latex

    The html version of the documentation, as well as the ``README.md`` file in the root directory of the repository, and the pdf document you are currently reading are automatically generated from the docstrings in the source code and reStructuredText source files in the repository.

Note that for building the pdf version of the documentation, you need to have ``xelatex`` installed, which comes with the MiKTeX distribution of LaTeX :cite:`MiKTeX`. Then, run the following commands to build the html and pdf versions of the documentation, and to auto-generate ``README.md``.

.. code-block:: shell

    .venv\Scripts\activate
    cd docs
    make clean
    make html
    make markdown
    make latex
    cd _build/latex
    xelatex wavesim
    xelatex wavesim


Reporting bugs and contributing
--------------------------------------------------
Bugs can be reported through the GitHub issue tracking system. Better than reporting bugs, we encourage users to *contribute bug fixes, optimizations, and other improvements*. These contributions can be made in the form of a pull request :cite:`zandonellaMassiddaOpenScience2022`, which will be reviewed by the development team and integrated into the package when appropriate. Please contact the current development team through GitHub :cite:`wavesim_py` or the `www.wavesim.org <https://www.wavesim.org/>`_ forum to coordinate such contributions.
