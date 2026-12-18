# pyensmallen

I wrote these [ensmallen](https://ensmallen.org/) bindings to fit econometric models in Python. Use a regression class directly or give the C++ optimizers your own objective. The base install needs only NumPy.

```bash
pip install pyensmallen
```

Two stores average two and four orders a day. Fit a Poisson regression with a store indicator and exponentiate the slope to get the rate ratio.

```python
import numpy as np
import pyensmallen as pe

store = np.repeat([0, 1], 4)[:, None]
orders = np.array([1, 2, 1, 4, 2, 5, 4, 5])

fit = pe.Poisson().fit(store, orders)
print(fit.predict([[0], [1]]).round(2))  # [2. 4.]
print(np.exp(fit.coef_[0]).round(2))     # 2.0
```

The same `.fit(X, y)` works for `OLS`, `Logit`, `Probit`, `MultinomialLogit`, `NegativeBinomial` and `GammaRegression`. Use `fit.summary(covariance_type="robust")` for sandwich standard errors or set `inference=False` in the constructor when you only need predictions.

Install `pyensmallen[jax]` for automatic differentiation or `pyensmallen[gmm]` for [two-step GMM](https://apoorvalal.github.io/pyensmallen/gmm.html) with JAX and pandas.

[Docs](https://apoorvalal.github.io/pyensmallen/) · [Estimators](https://apoorvalal.github.io/pyensmallen/estimators.html) · [Custom objectives](https://apoorvalal.github.io/pyensmallen/optimizers.html) · [Notebooks](https://apoorvalal.github.io/pyensmallen/notebooks.html) · [Fit times](https://apoorvalal.github.io/pyensmallen/benchmarks.html) · [API reference](https://apoorvalal.github.io/pyensmallen/reference/) · [Building from source](https://github.com/apoorvalal/pyensmallen/blob/master/CONTRIBUTING.md)
