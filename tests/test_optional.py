"""Optional stacks must leave a NumPy-only import and existing JAX settings intact."""

import subprocess
import sys

import numpy as np
import pytest

import pyensmallen as pe


def test_lazy_import():
    code = """
import sys
from pyensmallen import *
for module in ('jax', 'jaxlib', 'pandas', 'scipy', 'optax', 'pyensmallen.gmm'):
    assert module not in sys.modules, module
assert OLS is LinearRegression
assert LBFGS is L_BFGS
# Simulate a minimal environment even when running with the test extras.
sys.modules["jax"] = None
import pyensmallen as pe
for attr, extra in (("JaxObjective", "[jax]"), ("EnsmallenEstimator", "[gmm]")):
    try:
        getattr(pe, attr)
    except ImportError as exc:
        assert "pyensmallen" + extra in str(exc)
    else:
        raise AssertionError(attr)
"""
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


@pytest.mark.parametrize("jit", [False, True])
def test_autodiff(jit):
    jax = pytest.importorskip("jax")
    before = jax.config.x64_enabled
    loss = pe.JaxObjective(lambda x: ((x - 1.5) ** 2).sum(), jit=jit)
    result = pe.LBFGS().optimize(loss, [0.0, -1.0])
    np.testing.assert_allclose(result, 1.5, atol=1e-9)
    assert jax.config.x64_enabled == before


def test_iv_two_step_and_custom_weights():
    jax = pytest.importorskip("jax")
    pytest.importorskip("pandas")
    before = jax.config.x64_enabled
    rng = np.random.default_rng(54)
    n = 400
    z = np.column_stack((np.ones(n), rng.normal(size=(n, 2))))
    x = np.column_stack((np.ones(n), z[:, 1] + z[:, 2] + rng.normal(size=n)))
    y = x @ [-0.5, 1.2] + (1 + np.abs(z[:, 1])) * rng.normal(size=n)

    def solution(w):
        a = x.T @ z @ w @ z.T
        return np.linalg.solve(a @ x, a @ y)

    beta = solution(np.eye(3))
    moments = z * (y - x @ beta)[:, None]
    w = np.linalg.inv(moments.T @ moments / n + 1e-8 * np.eye(3))
    assert pe.GMM is pe.EnsmallenEstimator
    model = pe.GMM(pe.GMM.iv_moment).fit(z, y, x)
    np.testing.assert_allclose(model.W_, w, atol=1e-6)
    np.testing.assert_allclose(model.theta_, solution(w), atol=1e-6)
    assert "boot_se" not in model.summary()
    model.bootstrap_scores(n_bootstrap=10, seed=42)
    assert "boot_se" in model.summary()
    custom = np.diag([1.0, 2.0, 3.0])
    model = pe.GMM(pe.GMM.iv_moment, custom).fit(z, y, x)
    np.testing.assert_allclose(model.theta_, solution(custom), atol=1e-6)
    assert jax.config.x64_enabled == before
