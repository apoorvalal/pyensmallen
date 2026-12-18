"""NumPy estimators and native ensmallen optimizers. JAX is opt-in."""

from . import _pyensmallen as _native
from . import losses
from .estimators import (
    OLS,
    GammaRegression,
    LinearRegression,
    LogisticRegression,
    Logit,
    MultinomialLogisticRegression,
    MultinomialLogit,
    NegativeBinomial,
    NegativeBinomialRegression,
    Poisson,
    PoissonRegression,
    Probit,
    ProbitRegression,
)
from .losses import linear_obj, logistic_obj, poisson_obj

# The set of compiled algorithms depends on the installed ensmallen headers.
_optimizers = {
    name: getattr(_native, name) for name in dir(_native) if not name.startswith("_")
}
globals().update(_optimizers)
LBFGS = _native.L_BFGS
__ensmallen_version__ = _native._version
__openmp__ = _native._openmp

__all__ = [
    "LBFGS",
    "OLS",
    "GammaRegression",
    "LinearRegression",
    "LogisticRegression",
    "Logit",
    "MultinomialLogisticRegression",
    "MultinomialLogit",
    "NegativeBinomial",
    "NegativeBinomialRegression",
    "Poisson",
    "PoissonRegression",
    "Probit",
    "ProbitRegression",
    "linear_obj",
    "logistic_obj",
    "losses",
    "poisson_obj",
]
__all__.extend(_optimizers)


def __getattr__(name):
    # Keep ordinary imports, including import *, independent of optional stacks.
    if name == "JaxObjective":
        from .autodiff import JaxObjective

        return JaxObjective
    if name in ("GMM", "EnsmallenEstimator"):
        from .gmm import EnsmallenEstimator

        return EnsmallenEstimator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
