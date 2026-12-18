# `pyensmallen`: python bindings for the [`ensmallen`](https://ensmallen.org/) library for numerical optimization


I wrote these [ensmallen](https://ensmallen.org/docs.html) bindings to fit econometric models in Python. You can use a regression class directly or give the C++ optimizers your own objective.

```python
import numpy as np
import pyensmallen as pe

rng = np.random.default_rng(42)
X = rng.normal(size=(1000, 3))
y = rng.poisson(np.exp(0.1 + X @ [0.2, -0.15, 0.1]))

model = pe.Poisson().fit(X, y)
print(model.summary(covariance_type="robust"))
print(model.predict(X[:5]))
```

Use the same interface for `OLS`, `Logit`, `Probit`, `MultinomialLogit`, `NegativeBinomial(dispersion=0.5)` and `GammaRegression`. The original long names still work. The [estimator guide](docs/estimators.qmd) covers inference, convergence checks and exact norm constraints. Set `inference=False` if you only need coefficients or predictions.

For a custom objective, start with [L-BFGS or one of the other optimizers](docs/optimizers.qmd). The stochastic optimizers accept `optimize_batches` for row-wise losses. GMM and automatic differentiation are optional.

## speed
`pyensmallen` is very fast. A comprehensive set of benchmarks is available in the `benchmarks` directory. The benchmarks are run on an intel 12th gen framework laptop. Benchmarks vary data size (sample size and number of covariates) and parametric family (linear, logistic, poisson) and compare `pyensmallen` with `scipy` and `statsmodels` (I initially also tried to keep `cvxpy` in the comparison set but it was far too slow to be in the running). At large data sizes, pyensmallen is roughly an order of magnitude faster than scipy, which in turn is an order of magnitude faster than statsmodels. So, a single statsmodels run takes around as long as a pyensmallen run that naively uses the nonparametric bootstrap for inference. This makes the bootstrap a viable option for inference in large data settings.

![](paper/benchmark_time.png)

## Installation

NumPy is the only Python runtime dependency of the base package. Source builds require a C++17 compiler, BLAS/LAPACK, Armadillo and ensmallen. Use ensmallen 3.11 for the complete set of bindings. Version 2.22.1 lacks delta-bar-delta and proximal methods.

| Use | Released package | From a checkout |
|---|---|---|
| Estimators and optimizers | `pip install pyensmallen` | `pip install .` |
| JAX objectives | `pip install 'pyensmallen[jax]'` | `pip install '.[jax]'` |
| JAX and GMM with pandas summaries | `pip install 'pyensmallen[gmm]'` | `pip install '.[gmm]'` |

The base package does not import JAX, SciPy or pandas. `from pyensmallen import JaxObjective` and `from pyensmallen import GMM` load their respective extras on demand. The existing `EnsmallenEstimator` name is still available. GMM now holds each weighting matrix fixed during optimization and updates it once between the two stages.

For editable development, install the native libraries first, then run

```bash
uv venv
uv pip install meson meson-python ninja pybind11 setuptools-scm
uv pip install --no-build-isolation -e '.[test]'
.venv/bin/python -m pytest -q
```

Use `'.[test,gmm]'` to include the JAX and GMM tests. The `full` extra includes the test, plotting and notebook tools. The autodiff notebooks also need `gmm` and Optax.

__documentation__

### doc-generation

The repository includes a Quarto documentation site in `docs/`. The docs are built from three sources:

- hand-written Quarto pages in `docs/*.qmd`
- generated API reference pages in `docs/reference/*.qmd`, built from Python and pybind11 docstrings with `quartodoc`
- executed notebook pages in `docs/notebooks/*.ipynb`

Use the render script instead of calling `quarto render` directly:

```bash
scripts/render_docs.sh
```

The script does the following:

- uses the repository `.venv` as the Quarto Python runtime
- forces JAX onto CPU so notebook execution is stable during docs builds
- copies the tracked notebooks from `notebooks/` into `docs/notebooks/`
- runs `quartodoc` to regenerate the API reference pages from docstrings
- runs `quarto render docs` to execute the notebooks and build the site

If you need the full docs toolchain first:

```bash
uv pip install --python .venv/bin/python meson meson-python ninja pybind11 setuptools-scm
uv pip install --python .venv/bin/python --no-build-isolation -e ".[full,gmm]" optax
```

The rendered site lands in `docs/_site/`. The generated API source pages land in `docs/reference/`.

__from wheel__
- download the appropriate `.whl` for your system from the more recent release listed in `Releases` and run `uv pip install ./pyensmallen...` OR
- copy the download url and run `uv pip install https://github.com/apoorvalal/pyensmallen/releases/download/<version>/pyensmallen-<version>-<pyversion>-linux_x86_64.whl`

## Documentation

GitHub Pages is served from the `gh-pages` branch. This repository does not
auto-publish the website when `master` changes, so updating the site is a
separate step.

After rendering the documentation site into `docs/_site/`, publish it with:

```bash
scripts/publish_docs.sh
```

The script:

- creates a temporary worktree for `gh-pages`
- syncs `docs/_site/` into that worktree
- commits the site update if anything changed
- pushes `gh-pages` to `origin`
