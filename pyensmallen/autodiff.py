"""Optional JAX interface for differentiable scalar objectives."""

import numpy as np

try:
    import jax
except ModuleNotFoundError as exc:
    if exc.name != "jax":
        raise
    raise ImportError("For JAX objectives run pip install 'pyensmallen[jax]'") from exc

try:
    from jax import enable_x64
except ImportError:  # JAX 0.4
    from jax.experimental import enable_x64


class JaxObjective:
    """Adapt a scalar JAX loss(params) to ensmallen's in-place gradient API.

    JIT compilation is enabled by default. Double precision is scoped to the
    objective call so other JAX code keeps its original precision settings.
    """

    def __init__(self, loss, *, jit=True):
        evaluate = jax.value_and_grad(loss)
        self._evaluate = jax.jit(evaluate) if jit else evaluate

    def __call__(self, params, gradient):
        with enable_x64():
            value, grad = self._evaluate(np.asarray(params, dtype=float))
            gradient[:] = np.asarray(grad)
            return float(value)
