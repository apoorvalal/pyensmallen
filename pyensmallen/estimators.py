"""NumPy estimators using ensmallen for coefficient estimation."""

from __future__ import annotations

from statistics import NormalDist

import numpy as np

from ._pyensmallen import L_BFGS, FrankWolfe, _normal_cdf
from .losses import _expit

_NORMAL = NormalDist()


def _features(X):
    x = np.asarray(X, dtype=float)
    if x.ndim != 2 or min(x.shape) == 0:
        raise ValueError("X must be a nonempty 2D array")
    if not np.isfinite(x).all():
        raise ValueError("X must be finite")
    return x


def _target(y, n):
    values = np.asarray(y)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1 or len(values) != n:
        raise ValueError("y must have one value per row of X")
    if values.dtype.kind in "fci" and not np.isfinite(values).all():
        raise ValueError("y must be finite")
    return values


def _weighted_cross(X, weights):
    # Avoid a second full design matrix for every covariance calculation.
    p = X.shape[1]
    out = np.zeros((p, p))
    for i in range(0, len(X), 65536):
        block = X[i : i + 65536]
        out += block.T @ (weights[i : i + len(block), None] * block)
    return out


class _BaseEstimator:
    """Shared estimation, diagnostics, and classical and HC0 inference.

    With alpha > 0, constrain the entire parameter vector (including intercepts)
    to the L2 or L1 ball of radius 1/alpha. With alpha = 0 use L-BFGS by
    default, or pass a configured smooth optimizer. Set inference=False to
    skip covariance calculations. l1_smoothing is retained for compatibility.
    """

    def __init__(
        self,
        alpha: float = 0.0,
        l1_ratio: float = 0.0,
        fit_intercept: bool = True,
        max_iterations: int = 1000,
        tolerance: float = 1e-8,
        l1_smoothing: float = 1e-6,
        *,
        inference: bool = True,
        optimizer=None,
    ):
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and non-negative")
        if not 0 <= l1_ratio <= 1:
            raise ValueError("l1_ratio must be between 0 and 1")
        if not np.isfinite(l1_smoothing) or l1_smoothing <= 0:
            raise ValueError("l1_smoothing must be strictly positive")
        if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        if optimizer is not None and (
            alpha or not callable(getattr(optimizer, "optimize", None))
        ):
            raise ValueError("optimizer must provide optimize() and requires alpha=0")
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        if not isinstance(fit_intercept, (bool, np.bool_)):
            raise TypeError("fit_intercept must be a boolean")
        self.fit_intercept = bool(fit_intercept)
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.l1_smoothing = l1_smoothing
        self.inference = inference
        self.optimizer = optimizer
        self.n_features_in_ = self.params_ = self.coef_ = self.intercept_ = None
        self.objective_value_ = self.optimizer_name_ = self.regularization_ = None
        self.converged_ = self.gradient_norm_ = self.n_evaluations_ = None
        self._set_covariances(None, None)

    def _encode(self, y):
        y = np.asarray(y, dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("y must be finite")
        return y

    def _initial_params(self, X, y):
        return np.zeros(X.shape[1])

    def _solver(self, size):
        if self.alpha:
            if self.l1_ratio not in (0, 1):
                raise ValueError(
                    "Exact regularization supports l1_ratio values of 0.0 (L2) or 1.0 (L1) only"
                )
            p = 1.0 if self.l1_ratio else 2.0
            return FrankWolfe(
                p, np.full(size, float(self.alpha)), self.max_iterations, self.tolerance
            ), f"l{int(p)}"
        if self.optimizer is not None:
            return self.optimizer, "none"
        opt = L_BFGS()
        opt.maxIterations = self.max_iterations
        opt.minGradientNorm = self.tolerance
        return opt, "none"

    def fit(self, X, y):
        """Estimate coefficients from a 2D design and one response per row.

        Returns self. The independent convergence check uses the norm of the
        mean gradient, or the Frank-Wolfe dual gap for constrained estimates.
        """
        x = _features(X)
        y = self._encode(_target(y, len(x)))
        design = np.column_stack((np.ones(len(x)), x)) if self.fit_intercept else x
        start = self._initial_params(design, y)
        solver, regularization = self._solver(start.size)
        if self.alpha:
            start.fill(0.0)

        calls = 0

        def objective(params, gradient):
            nonlocal calls
            calls += 1
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                loss, grad = self._loss_and_gradient(design, y, params)
                gradient[:] = grad / len(y)
            return float(loss / len(y)) if np.isfinite(loss) else np.inf

        params = np.asarray(solver.optimize(objective, start), dtype=float)
        if params.shape != start.shape or not np.isfinite(params).all():
            raise ValueError("optimizer returned invalid parameters")
        evaluations = calls
        grad = np.empty_like(params)
        value = objective(params, grad)
        if not np.isfinite(value) or not np.isfinite(grad).all():
            raise FloatingPointError(
                "nonfinite loss or gradient at returned parameters"
            )

        self.params_ = params
        self.n_features_in_ = x.shape[1]
        self.n_evaluations_ = evaluations
        self.objective_value_ = value
        self.optimizer_name_ = type(solver).__name__
        self.regularization_ = regularization
        self.gradient_norm_ = float(np.linalg.norm(grad))
        criterion = self.gradient_norm_
        if self.alpha:
            dual_norm = np.inf if self.l1_ratio else 2
            criterion = grad @ params + np.linalg.norm(grad, ord=dual_norm) / self.alpha
        self.converged_ = bool(criterion <= self.tolerance)
        self._split_params()
        self._set_covariances(None, None)
        if self.inference and not self.alpha:
            try:
                self._set_covariances(*self._covariances(design, y))
            except np.linalg.LinAlgError:
                # Predictions can still be defined for a singular design.
                pass
        return self

    def _split_params(self):
        self.intercept_ = float(self.params_[0]) if self.fit_intercept else 0.0
        self.coef_ = self.params_[int(self.fit_intercept) :].copy()

    def _split_vector(self, se):
        if se is None:
            return None, None
        return se[int(self.fit_intercept) :].copy(), float(
            se[0]
        ) if self.fit_intercept else None

    def _set_covariances(self, classical, robust):
        for prefix, cov in (("", classical), ("robust_", robust)):
            se = None if cov is None else np.sqrt(np.maximum(0, np.diag(cov)))
            slopes, intercept = self._split_vector(se)
            setattr(self, prefix + "covariance_", cov)
            setattr(self, prefix + "std_errors_", se)
            setattr(self, prefix + "coef_std_errors_", slopes)
            setattr(self, prefix + "intercept_std_error_", intercept)

    def _loss_and_gradient(self, X, y, params):
        loss, derivative = self._terms(X @ params, y)
        return loss, X.T @ derivative

    def _covariances(self, X, y):
        eta = X @ self.params_
        _, derivative = self._terms(eta, y)
        weights, scale = self._information(eta, y, len(y) - X.shape[1])
        fisher = X.T @ X if weights is None else _weighted_cross(X, weights)
        if np.linalg.matrix_rank(fisher) < fisher.shape[0]:
            raise np.linalg.LinAlgError("singular information")
        inv = np.linalg.inv(fisher)
        meat = _weighted_cross(X, derivative**2)
        return (None if scale is None else scale * inv), inv @ meat @ inv.T

    def _standard_errors(self, covariance_type):
        if self.params_ is None:
            raise ValueError("Call fit first")
        if covariance_type not in ("nonrobust", "robust"):
            raise ValueError("covariance_type must be 'nonrobust' or 'robust'")
        se = (
            self.robust_std_errors_ if covariance_type == "robust" else self.std_errors_
        )
        if se is None:
            raise ValueError(
                "Inference unavailable. Check inference, regularization and design rank."
            )
        return se

    def confidence_intervals(self, alpha=0.05, covariance_type="nonrobust"):
        """Two-sided normal intervals in the order of params_."""
        if not 0 < alpha < 1:
            raise ValueError("alpha must lie strictly between zero and one")
        se = self._standard_errors(covariance_type)
        width = -_NORMAL.inv_cdf(alpha / 2) * se
        return np.column_stack((self.params_ - width, self.params_ + width))

    def summary(self, alpha=0.05, covariance_type="nonrobust"):
        """Return coefficient, standard error and two confidence limits per row."""
        se = self._standard_errors(covariance_type)
        ci = self.confidence_intervals(alpha, covariance_type)
        return np.column_stack((self.params_, se, ci))

    def decision_function(self, X):
        """Return the linear predictor including the fitted intercept."""
        if self.params_ is None:
            raise ValueError("Call fit before prediction")
        x = _features(X)
        if x.shape[1] != self.n_features_in_:
            raise ValueError(f"expected {self.n_features_in_} features")
        return x @ self.coef_.T + self.intercept_


class LinearRegression(_BaseEstimator):
    """Gaussian linear regression with identity link and least-squares loss."""

    def _terms(self, eta, y):
        residual = eta - y
        return 0.5 * (residual @ residual), residual

    def _information(self, eta, y, df):
        residual = eta - y
        return None, residual @ residual / df if df > 0 else None

    def predict(self, X):
        """Predict the conditional mean."""
        return self.decision_function(X)

    def score(self, X, y):
        """Coefficient of determination (R squared)."""
        predicted = self.predict(X)
        y = self._encode(_target(y, len(predicted)))
        residual = y - predicted
        total = y - y.mean()
        denom = total @ total
        if denom == 0:
            return float(np.allclose(residual, 0.0))
        return float(1 - residual @ residual / denom)


class _Classifier(_BaseEstimator):
    def predict(self, X):
        """Predict the most probable class."""
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]

    def score(self, X, y):
        """Fraction of labels predicted correctly."""
        predicted = self.predict(X)
        return float(np.mean(predicted == _target(y, len(predicted))))


class _Binary(_Classifier):
    def _encode(self, y):
        y = super()._encode(y)
        if not np.isin(y, (0, 1)).all() or y.min() == y.max():
            raise ValueError("expected both binary outcomes encoded as 0 and 1")
        return y

    def _initial_params(self, X, y):
        params = super()._initial_params(X, y)
        if self.fit_intercept:
            params[0] = self._link(y.mean())
        return params

    def _split_params(self):
        super()._split_params()
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X):
        """Return two columns in class order, P(Y=0) and P(Y=1)."""
        p = self._probability(self.decision_function(X))
        return np.column_stack((1.0 - p, p))

    def predict(self, X):
        """Classify using a probability threshold of 0.5."""
        return (self.decision_function(X) >= 0).astype(int)


class LogisticRegression(_Binary):
    """Bernoulli regression with the logit link."""

    _probability = staticmethod(_expit)

    def _link(self, p):
        return np.log(p) - np.log1p(-p)

    def _terms(self, eta, y):
        loss = np.logaddexp(0.0, (1.0 - 2.0 * y) * eta).sum()
        return loss, _expit(eta) - y

    def _information(self, eta, y, df):
        p = _expit(eta)
        return p * (1.0 - p), 1.0


class ProbitRegression(_Binary):
    """Bernoulli regression with a standard normal CDF as the inverse link."""

    _probability = staticmethod(_normal_cdf)

    def _link(self, p):
        return _NORMAL.inv_cdf(p)

    def _terms(self, eta, y):
        sign = 2.0 * y - 1.0
        z = sign * eta
        # Evaluate log Phi directly in the left tail via the Mills expansion.
        log_pdf = -0.5 * z**2 - 0.5 * np.log(2.0 * np.pi)
        tail = z < -30
        log_p = np.log(_normal_cdf(np.maximum(z, -30.0)))
        t = -z[tail]
        u = 1.0 / t**2
        mills = (1.0 - u * (1.0 - u * (3.0 - u * (15.0 - u * 105.0)))) / t
        log_p[tail] = log_pdf[tail] + np.log(mills)
        ratio = np.exp(log_pdf - log_p)
        ratio[tail] = 1.0 / mills
        return -log_p.sum(), -sign * ratio

    def _information(self, eta, y, df):
        denominator = _normal_cdf(eta) * _normal_cdf(-eta)
        return np.exp(-(eta**2)) / (2 * np.pi * np.maximum(denominator, 1e-300)), 1.0


class _LogMean(_BaseEstimator):
    def _encode(self, y):
        y = super()._encode(y)
        if np.any(y < 0) or not np.any(y > 0):
            raise ValueError(
                "expected non-negative outcomes with at least one positive value"
            )
        return y

    def _initial_params(self, X, y):
        params = super()._initial_params(X, y)
        if self.fit_intercept:
            params[0] = np.log(y.mean())
        return params

    def predict(self, X):
        """Predict the conditional mean using the inverse log link."""
        return np.exp(self.decision_function(X))

    def score(self, X, y):
        """Negative mean unit deviance. A perfect prediction scores zero."""
        eta = self.decision_function(X)
        y = _BaseEstimator._encode(self, _target(y, len(eta)))
        if np.any(y < 0):
            raise ValueError("expected non-negative outcomes")
        return -float(self._deviance(eta, y).mean())


class PoissonRegression(_LogMean):
    """Poisson regression with log link. Nonnegative fractional responses are allowed."""

    def _terms(self, eta, y):
        mu = np.exp(eta)
        return np.sum(mu - y * eta), mu - y

    def _information(self, eta, y, df):
        return np.exp(eta), 1.0

    def _deviance(self, eta, y):
        with np.errstate(divide="ignore", invalid="ignore"):
            return 2 * (np.where(y > 0, y * (np.log(y) - eta), 0) - y + np.exp(eta))


class NegativeBinomialRegression(_LogMean):
    """NB2 regression with fixed dispersion and variance mu + dispersion * mu**2."""

    def __init__(self, *args, dispersion=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        if not np.isfinite(dispersion) or dispersion <= 0:
            raise ValueError("dispersion must be finite and positive")
        self.dispersion = float(dispersion)

    def _terms(self, eta, y):
        r = 1.0 / self.dispersion
        z = eta - np.log(r)
        loss = r * np.logaddexp(0, z) + y * np.logaddexp(0, -z)
        return loss.sum(), (y + r) * _expit(z) - y

    def _information(self, eta, y, df):
        r = 1.0 / self.dispersion
        return r * _expit(eta - np.log(r)), 1.0

    def _deviance(self, eta, y):
        r = 1.0 / self.dispersion
        with np.errstate(divide="ignore", invalid="ignore"):
            first = np.where(y > 0, y * (np.log(y) - eta), 0)
        return 2 * (first - (y + r) * (np.log(y + r) - np.logaddexp(eta, np.log(r))))


class GammaRegression(_LogMean):
    """Gamma regression with log link and Pearson dispersion for inference."""

    def _encode(self, y):
        y = super()._encode(y)
        if np.any(y <= 0):
            raise ValueError("Gamma responses must be strictly positive")
        return y

    def _terms(self, eta, y):
        ratio = y * np.exp(-eta)
        return (eta + ratio).sum(), 1.0 - ratio

    def _information(self, eta, y, df):
        residual = y * np.exp(-eta) - 1.0
        return None, residual @ residual / df if df > 0 else None

    def _deviance(self, eta, y):
        if np.any(y <= 0):
            raise ValueError("Gamma responses must be strictly positive")
        return 2 * (y * np.exp(-eta) - 1 - np.log(y) + eta)


class MultinomialLogit(_Classifier):
    """Multinomial logit with the first sorted class as reference.

    coef_ has one row per non-reference class. params_ and summary() use
    class-major order with the intercept first in each block.
    """

    def fit(self, X, y):
        """Fit a reference-category model to numeric or string labels."""
        classes, encoded = np.unique(_target(y, len(X)), return_inverse=True)
        if len(classes) < 2:
            raise ValueError("expected at least two classes")
        super().fit(X, encoded)
        self.classes_ = classes
        return self

    def _encode(self, y):
        return y.astype(np.intp, copy=False)

    def _initial_params(self, X, y):
        counts = np.bincount(y)
        params = np.zeros((len(counts) - 1, X.shape[1]))
        if self.fit_intercept:
            params[:, 0] = np.log(counts[1:] / counts[0])
        return params.ravel()

    def _split_params(self):
        slopes, intercept = self._split_vector(self.params_)
        self.coef_ = slopes
        self.intercept_ = intercept if self.fit_intercept else np.zeros(len(slopes))

    def _split_vector(self, se):
        if se is None:
            return None, None
        matrix = se.reshape(-1, self.n_features_in_ + int(self.fit_intercept))
        if self.fit_intercept:
            return matrix[:, 1:].copy(), matrix[:, 0].copy()
        return matrix.copy(), None

    @staticmethod
    def _probabilities(logits, y=None):
        z = np.column_stack((np.zeros(len(logits)), logits))
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        total = p.sum(axis=1)
        loss = None
        if y is not None:
            loss = (np.log(total) - z[np.arange(len(y)), y]).sum()
        p /= total[:, None]
        return p, loss

    def _loss_and_gradient(self, X, y, params):
        logits = X @ params.reshape(-1, X.shape[1]).T
        p, loss = self._probabilities(logits, y)
        p[np.arange(len(y)), y] -= 1
        return loss, (p[:, 1:].T @ X).ravel()

    def predict_proba(self, X):
        """Return probabilities in classes_ order, including the reference."""
        return self._probabilities(self.decision_function(X))[0]

    def _covariances(self, X, y):
        p = self._probabilities(X @ self.params_.reshape(-1, X.shape[1]).T)[0][:, 1:]
        errors = p - (y[:, None] == np.arange(1, p.shape[1] + 1))
        fisher = np.empty((self.params_.size, self.params_.size))
        meat = np.empty_like(fisher)
        k = X.shape[1]
        for a in range(p.shape[1]):
            rows = slice(a * k, (a + 1) * k)
            for b in range(a + 1):
                cols = slice(b * k, (b + 1) * k)
                weights = p[:, a] * ((a == b) - p[:, b])
                fisher[rows, cols] = _weighted_cross(X, weights)
                meat[rows, cols] = _weighted_cross(X, errors[:, a] * errors[:, b])
                fisher[cols, rows] = fisher[rows, cols].T
                meat[cols, rows] = meat[rows, cols].T
        if np.linalg.matrix_rank(fisher) < len(fisher):
            raise np.linalg.LinAlgError("singular information")
        inv = np.linalg.inv(fisher)
        return inv, inv @ meat @ inv.T


# Short econometric names alongside the original estimator API.
OLS = LinearRegression
Logit = LogisticRegression
Poisson = PoissonRegression
Probit = ProbitRegression
NegativeBinomial = NegativeBinomialRegression
MultinomialLogisticRegression = MultinomialLogit
