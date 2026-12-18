"""Optional JAX estimation and pandas summaries for moment models."""

import functools
from collections.abc import Callable
from statistics import NormalDist

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    import pandas as pd
except ModuleNotFoundError as exc:
    if exc.name not in ("jax", "pandas"):
        raise
    raise ImportError("For GMM run pip install 'pyensmallen[gmm]'") from exc

from . import _pyensmallen as pe
from .autodiff import enable_x64


def _double_precision(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with enable_x64():
            return fn(*args, **kwargs)

    return wrapped


class EnsmallenEstimator:
    """
    Generalized method of moments estimator with JAX-powered derivatives.

    The estimator uses JAX to evaluate gradients and Jacobians while relying
    on the ``pyensmallen`` optimization backend for numerical minimization.
    It supports two-step GMM through an optimal weighting matrix update and
    provides asymptotic as well as bootstrap-based uncertainty estimates.
    """

    def __init__(
        self,
        moment_cond: Callable,
        weighting_matrix: str | np.ndarray = "optimal",
    ):
        """
        Initialize a GMM estimator.

        Parameters
        ----------
        moment_cond : Callable
            Moment function returning the per-observation moment vector
            ``g_i(z_i, y_i, x_i, beta)``. The function must be compatible with
            JAX arrays.
        weighting_matrix : {"optimal", "identity"} or ndarray, default="optimal"
            Weighting matrix used in the GMM criterion. When set to
            ``"optimal"``, the estimator performs a two-step update using the
            sample covariance of the moment conditions.
        """

        self.moment_cond = moment_cond
        if isinstance(weighting_matrix, str) and weighting_matrix not in (
            "optimal",
            "identity",
        ):
            raise ValueError(
                "weighting_matrix must be 'optimal', 'identity' or an array"
            )
        self.weighting_matrix = weighting_matrix

        # Initialize attributes that will be set during fit
        self.z_ = None
        self.y_ = None
        self.x_ = None
        self.n_ = None
        self.k_ = None
        self.W_ = None
        self.theta_ = None
        self.Gamma_ = None
        self.vtheta_ = None
        self.std_errors_ = None
        self.bootstrap_thetas_ = None
        self.bootstrap_std_errors_ = None

        # JAX-specific attributes
        self.z_jax_ = None
        self.y_jax_ = None
        self.x_jax_ = None
        self.W_jax_ = None

    @_double_precision
    def gmm_objective(self, beta: np.ndarray, gradient: np.ndarray) -> float:
        """
        Compute GMM objective function value and gradient for PyEnsmallen.

        Parameters
        ----------
        beta : ndarray of shape (n_params,)
            Candidate parameter vector.
        gradient : ndarray of shape (n_params,)
            Output array filled in-place with the gradient of the criterion.

        Returns
        -------
        float
            Value of the GMM objective at ``beta``.
        """
        if self.W_jax_ is None:
            raise ValueError("Call fit first")
        value, grad = self._value_and_grad(
            jnp.asarray(beta, dtype=jnp.float64),
            self.z_jax_,
            self.y_jax_,
            self.x_jax_,
            self.W_jax_,
        )
        gradient[:] = np.asarray(grad)
        return float(value)

    def optimal_weighting_matrix(
        self,
        moments: np.ndarray,
        epsi: float = 1e-8,
    ) -> np.ndarray:
        """
        Compute the optimal GMM weighting matrix.

        Parameters
        ----------
        moments : ndarray of shape (n_samples, n_moments)
            Per-observation moment evaluations at the current parameter value.
        epsi : float, default=1e-8
            Diagonal regularization added before inversion for numerical
            stability.

        Returns
        -------
        ndarray of shape (n_moments, n_moments)
            Estimated optimal weighting matrix.
        """
        # Compute the moment covariance matrix with regularization for stability
        S = (1 / self.n_) * (moments.T @ moments)
        epsilon = epsi * np.eye(S.shape[0])
        return np.linalg.inv(S + epsilon)

    @_double_precision
    def fit(
        self,
        z: np.ndarray,
        y: np.ndarray,
        x: np.ndarray,
        verbose: bool = False,
    ) -> "EnsmallenEstimator":
        """
        Fit the GMM model using PyEnsmallen optimizer with JAX gradients.

        Parameters
        ----------
        z : ndarray of shape (n_samples, n_instruments)
            Instrument matrix.
        y : ndarray of shape (n_samples,)
            Outcome vector.
        x : ndarray of shape (n_samples, n_params)
            Regressor matrix. Include a column of ones if an intercept is
            desired.
        verbose : bool, default=False
            Whether to print optimization and inference warnings.

        Returns
        -------
        self
            Fitted estimator.
        """
        z, y, x = (np.asarray(a, dtype=float) for a in (z, y, x))
        if (
            x.ndim != 2
            or z.ndim != 2
            or min(*x.shape, *z.shape) == 0
            or len(z) != len(x)
            or y.shape != (len(x),)
        ):
            raise ValueError(
                "Expected two design matrices and a vector with matching rows"
            )
        if not all(np.isfinite(a).all() for a in (z, y, x)):
            raise ValueError("GMM data must be finite")
        self.z_, self.y_, self.x_ = z, y, x
        self.n_, self.k_ = x.shape
        self.z_jax_, self.y_jax_, self.x_jax_ = map(jnp.asarray, (z, y, x))
        self.bootstrap_thetas_ = self.bootstrap_std_errors_ = None
        self.Gamma_ = self.vtheta_ = self.std_errors_ = None
        self.theta_ = self.W_ = self.W_jax_ = None
        start = np.linalg.lstsq(x, y, rcond=None)[0]
        args = self.z_jax_, self.y_jax_, self.x_jax_
        moments = self._jit_moment_cond(start, *args)
        if moments.ndim != 2 or moments.shape[0] != self.n_ or moments.shape[1] == 0:
            raise ValueError("moment_cond must return one row per observation")
        q = moments.shape[1]
        rule = self.weighting_matrix
        self.W_ = np.eye(q) if isinstance(rule, str) else np.asarray(rule, dtype=float)
        if self.W_.shape != (q, q) or not np.isfinite(self.W_).all():
            raise ValueError(
                "Expected a finite square weight matrix with one row per moment"
            )
        self.W_jax_ = jnp.asarray(self.W_)

        # Hold W fixed inside each solve, including during line searches.
        self.theta_ = pe.L_BFGS().optimize(self.gmm_objective, start)
        if isinstance(rule, str) and rule == "optimal":
            moments = self._jit_moment_cond(self.theta_, *args)
            self.W_ = self.optimal_weighting_matrix(np.asarray(moments))
            self.W_jax_ = jnp.asarray(self.W_)
            self.theta_ = pe.L_BFGS().optimize(self.gmm_objective, self.theta_)

        # Compute standard errors
        try:
            self.compute_asymptotic_variance()
        except np.linalg.LinAlgError as e:
            if verbose:
                print(f"Error computing standard errors: {e}")
            self.std_errors_ = None
        return self

    @staticmethod
    def iv_moment(
        z: np.ndarray | jnp.ndarray,
        y: np.ndarray | jnp.ndarray,
        x: np.ndarray | jnp.ndarray,
        beta: np.ndarray | jnp.ndarray,
    ) -> np.ndarray | jnp.ndarray:
        """
        Standard IV moment function: z_i * (y_i - x_i'β).

        Works with both NumPy and JAX arrays.

        Parameters
        ----------
        z : ndarray
            Instrument matrix.
        y : ndarray
            Outcome vector.
        x : ndarray
            Regressor matrix.
        beta : ndarray
            Parameter vector.

        Returns
        -------
        ndarray
            Matrix of per-observation moment conditions.
        """
        if isinstance(z, jnp.ndarray):
            # JAX implementation
            residuals = y - jnp.dot(x, beta)
            return z * residuals[:, jnp.newaxis]
        else:
            # NumPy implementation
            return z * (y - x @ beta)[:, np.newaxis]

    ######################################################################
    def summary(
        self,
        prec: int = 4,
        param_names: list | None = None,
    ) -> pd.DataFrame:
        """
        Generate summary statistics for the fitted model.

        Parameters
        ----------
        prec : int, default=4
            Number of decimal places used in the reported table.
        param_names : list of str or None, default=None
            Optional parameter labels. When omitted, parameters are labeled
            ``theta_0``, ``theta_1``, and so on.

        Returns
        -------
        DataFrame
            Summary table containing coefficients, standard errors,
            test statistics, p-values, and confidence intervals.
        """
        if not hasattr(self, "theta_") or self.std_errors_ is None:
            raise ValueError("Model must be fitted with valid standard errors first")

        # Calculate t-statistics and p-values
        t_stats = self.theta_ / self.std_errors_
        p_values = 2 * pe._normal_cdf(-np.abs(t_stats))

        # 95% confidence intervals
        ci_lower = self.theta_ - NormalDist().inv_cdf(0.975) * self.std_errors_
        ci_upper = self.theta_ + NormalDist().inv_cdf(0.975) * self.std_errors_

        # Create parameter names
        if param_names is None:
            param_names = [f"θ_{i}" for i in range(len(self.theta_))]

        # Create summary DataFrame
        result = pd.DataFrame(
            {
                "parameter": param_names,
                "coef": np.round(self.theta_, prec),
                "std err": np.round(self.std_errors_, prec),
                "t": np.round(t_stats, prec),
                "p-value": np.round(p_values, prec),
                "[0.025": np.round(ci_lower, prec),
                "0.975]": np.round(ci_upper, prec),
            }
        )

        # Add bootstrap standard errors if available
        if self.bootstrap_std_errors_ is not None:
            result["boot_se"] = np.round(self.bootstrap_std_errors_, prec)
            result["ratio"] = np.round(
                self.bootstrap_std_errors_ / self.std_errors_, prec
            )

        return result

    @_double_precision
    def compute_asymptotic_variance(self) -> None:
        """
        Compute the asymptotic covariance matrix and standard errors.

        Returns
        -------
        None
            Updates ``vtheta_`` and ``std_errors_`` in place.
        """
        # 1. Jacobian of moment conditions: G = E[∂g/∂β']
        self.Gamma_ = self.jacobian_moment_cond()

        # 2. Final moments and variance of moments: Ω = Var(g_i)
        final_moments = self.moment_cond(self.z_, self.y_, self.x_, self.theta_)
        self.Omega_ = (1 / self.n_) * (final_moments.T @ final_moments)

        # 3. Final weighting matrix W (set during the last optimization step)
        G, W, Omega = self.Gamma_, self.W_, self.Omega_

        # 4. Assemble the sandwich formula: (G'WG)⁻¹ (G'WΩWG) (G'WG)⁻¹
        try:
            inv_GWG = np.linalg.inv(G.T @ W @ G)
        except np.linalg.LinAlgError:
            raise np.linalg.LinAlgError(
                "G'WG is singular. The model may be underidentified."
            )

        meat = G.T @ W @ Omega @ W @ G
        self.vtheta_ = inv_GWG @ meat @ inv_GWG

        # Standard errors: sqrt(diag(vtheta) / n)
        self.std_errors_ = np.sqrt(np.diag(self.vtheta_) / self.n_)

    @_double_precision
    def jacobian_moment_cond(self) -> np.ndarray:
        """
        Compute Jacobian of moment conditions using JAX.

        Returns
        -------
        ndarray of shape (n_moments, n_params)
            Jacobian of the mean moment vector with respect to the parameters.
        """
        # Use JAX's jacfwd to compute the Jacobian of mean moment conditions
        beta_jax = jnp.array(self.theta_, dtype=jnp.float64)
        jac_fn = jax.jacfwd(
            lambda b: self._jit_mean_moment_fn(b, self.z_jax_, self.y_jax_, self.x_jax_)
        )
        jac = jac_fn(beta_jax)

        return np.array(jac)

    ######################################################################
    @_double_precision
    def bootstrap_scores(
        self,
        n_bootstrap: int = 1000,
        seed: int | None = None,
        verbose: bool = False,
    ) -> np.ndarray:
        """
        Compute bootstrap standard errors using the fast score bootstrap method.

        This method is computationally more efficient than the full bootstrap.
        It bootstraps the score functions (moment conditions) rather than
        recomputing the GMM estimator for each bootstrap sample.

        Parameters
        ----------
        n_bootstrap : int, default=1000
            Number of bootstrap draws.
        seed : int or None, default=None
            Random seed for reproducibility.
        verbose : bool, default=False
            Whether to print bootstrap progress.

        Returns
        -------
        ndarray of shape (n_params,)
            Bootstrap standard errors for the fitted parameter vector.
        """
        if self.theta_ is None:
            raise ValueError("Model must be fitted first")

        rng = np.random.default_rng(seed)

        # Ensure JAX arrays are initialized
        if self.z_jax_ is None:
            self.z_jax_ = jnp.array(self.z_, dtype=jnp.float64)
            self.y_jax_ = jnp.array(self.y_, dtype=jnp.float64)
            self.x_jax_ = jnp.array(self.x_, dtype=jnp.float64)

        # Compute the jacobian of moment conditions (Gamma matrix)
        if self.Gamma_ is None:
            self.Gamma_ = self.jacobian_moment_cond()

        # Compute the inverse of Gamma'WGamma
        if not hasattr(self, "vtheta_") or self.vtheta_ is None:
            self.compute_asymptotic_variance()

        # Compute estimated M matrix (defined in the method description)
        # M = (Gamma'WGamma)^(-1) * Gamma'W

        G, W = self.Gamma_, self.W_
        inv_GWG = np.linalg.inv(G.T @ W @ G)
        M = -inv_GWG @ G.T @ W

        # Compute the score functions for each observation
        # Z_i = g(X_i, theta)
        Z = self.moment_cond(self.z_, self.y_, self.x_, self.theta_)
        Z_mean = np.mean(Z, axis=0)

        # Store bootstrap parameter estimates
        bootstrap_thetas = np.zeros((n_bootstrap, len(self.theta_)))

        # Create bootstrap indices for sampling scores
        n = self.n_

        for b in range(n_bootstrap):
            if verbose and (b + 1) % 100 == 0:
                print(f"Bootstrap iteration {b + 1}/{n_bootstrap}")

            # Generate bootstrap sample indices
            indices = rng.choice(n, size=n, replace=True)

            # Bootstrap the scores
            Z_boot = Z[indices]
            Z_boot_mean = np.mean(Z_boot, axis=0)

            # Compute bootstrap estimate using fast method
            # theta^* = theta + M(Z^* - Z)
            delta = Z_boot_mean - Z_mean
            theta_boot = self.theta_ + M @ delta

            bootstrap_thetas[b] = theta_boot

        # Calculate bootstrap standard errors
        bootstrap_se = np.std(bootstrap_thetas, axis=0)

        # Store the bootstrap results
        self.bootstrap_thetas_ = bootstrap_thetas
        self.bootstrap_std_errors_ = bootstrap_se

        return bootstrap_se

    def bootstrap_full(
        self,
        n_bootstrap: int = 1000,
        seed: int | None = None,
        batch_size: int = 50,
        verbose: bool = False,
    ) -> np.ndarray:
        """
        Compute bootstrap standard errors using batched processing.

        Parameters
        ----------
        n_bootstrap : int, default=1000
            Number of bootstrap draws.
        seed : int or None, default=None
            Random seed for reproducibility.
        batch_size : int, default=50
            Number of bootstrap problems processed together.
        verbose : bool, default=False
            Whether to print bootstrap progress.

        Returns
        -------
        ndarray of shape (n_params,)
            Bootstrap standard errors for the fitted parameter vector.
        """
        if self.theta_ is None:
            raise ValueError("Model must be fitted first")

        rng = np.random.default_rng(seed)

        # Create bootstrap indices
        n = self.n_
        bootstrap_indices = rng.choice(n, size=(n_bootstrap, n), replace=True)
        bootstrap_thetas = []

        # Process bootstraps in batches to improve memory efficiency
        for batch_start in range(0, n_bootstrap, batch_size):
            batch_end = min(batch_start + batch_size, n_bootstrap)
            batch_indices = bootstrap_indices[batch_start:batch_end]

            batch_results = []
            for i, indices in enumerate(batch_indices):
                iter_num = batch_start + i
                theta_boot = self._run_single_bootstrap(indices)
                batch_results.append(theta_boot)

                if verbose and (iter_num + 1) % 10 == 0:
                    print(
                        f"Completed {iter_num + 1}/{n_bootstrap} bootstrap iterations"
                    )

            bootstrap_thetas.extend(batch_results)

            if verbose:
                print(
                    f"Completed batch {batch_start // batch_size + 1}/{(n_bootstrap - 1) // batch_size + 1}"
                )

        # Convert results to array
        bootstrap_thetas = np.array(bootstrap_thetas)

        # Calculate bootstrap standard errors
        bootstrap_se = np.std(bootstrap_thetas, axis=0)

        # Store the bootstrap results
        self.bootstrap_thetas_ = bootstrap_thetas
        self.bootstrap_std_errors_ = bootstrap_se

        return bootstrap_se

    def _run_single_bootstrap(self, indices):
        # Sample data using the indices
        z_boot = self.z_[indices]
        y_boot = self.y_[indices]
        x_boot = self.x_[indices]

        # Create a new estimator instance
        estimator = EnsmallenEstimator(self.moment_cond, self.weighting_matrix)
        estimator.fit(z_boot, y_boot, x_boot)

        return estimator.theta_

    ######################################################################
    # internals, jitted functions
    def _moment_cond_jax(self, z, y, x, beta):
        """
        JAX-compatible wrapper for moment conditions function.

        Args:
            z: Instrument matrix (JAX array)
            y: Outcome vector (JAX array)
            x: Covariate matrix (JAX array)
            beta: Parameter vector (JAX array)

        Returns:
            Matrix of moment conditions (JAX array)
        """
        return self.moment_cond(z, y, x, beta)

    # JIT-compiled functions
    @functools.partial(jax.jit, static_argnums=(0,))
    def _jit_moment_cond(self, beta, z, y, x):
        """JIT-compiled moment conditions"""
        return self._moment_cond_jax(z, y, x, beta)

    @functools.partial(jax.jit, static_argnums=(0,))
    @functools.partial(jax.value_and_grad, argnums=1)
    def _value_and_grad(self, beta, z, y, x, W):
        """JIT-compiled objective function"""
        moments = self._jit_moment_cond(beta, z, y, x)
        mavg = jnp.mean(moments, axis=0)
        return mavg.T @ W @ mavg

    @functools.partial(jax.jit, static_argnums=(0,))
    def _jit_mean_moment_fn(self, beta, z, y, x):
        """JIT-compiled mean of moment conditions"""
        moments = self._moment_cond_jax(z, y, x, beta)
        return jnp.mean(moments, axis=0)
