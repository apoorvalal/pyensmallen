# Working from source

Use Python 3.10 or newer, a C++17 compiler, BLAS/LAPACK, Armadillo and ensmallen. Install the native libraries through your package manager or conda-forge. Use ensmallen 3.11 for the delta-bar-delta and proximal solvers. If you installed the libraries outside the system paths, set `CMAKE_PREFIX_PATH` and `PKG_CONFIG_PATH` to point Meson at that installation.

```bash
uv venv
uv pip install meson meson-python ninja pybind11 setuptools-scm
uv pip install --no-build-isolation -e '.[test,gmm]'
.venv/bin/python -m pytest -q
```

Use `.[test]` to skip JAX and GMM. For the comparison notebooks, add `.[full,gmm]` and Optax.

## Documentation

Install [Quarto](https://quarto.org/) and run `scripts/render_docs.sh`. The script reads optimizer signatures from the installed extension and renders the site to `docs/_site/`. It uses `.venv/bin/python` by default. To document a release, point `DOCS_PYTHON` at an environment containing the published wheel.

Preview the result with `python -m http.server --directory docs/_site`. The original notebooks live in [notebooks/](notebooks/).

## Publishing

The website and package ship separately. After reviewing the local site, maintainers can run `scripts/publish_docs.sh` with an up-to-date local `gh-pages` branch. That command commits the rendered site and pushes it to GitHub Pages. A push of a `v*` tag starts the package release workflow, including the PyPI upload.
