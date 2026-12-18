"""Check the estimator interface without requiring SciPy in the core tests."""

import numpy as np
import pytest

import pyensmallen as pe


def data():
    rng = np.random.default_rng(121)
    x = rng.normal(size=(1200, 3))
    eta = 0.35 + x @ [0.45, -0.3, 0.15]
    mu = np.exp(eta)
    binary = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    return x, {
        "OLS": eta + rng.normal(size=len(x)),
        "Logit": binary,
        "Probit": binary,
        "Poisson": rng.poisson(mu),
        "NegativeBinomial": rng.negative_binomial(2, 2 / (2 + mu)),
        "GammaRegression": rng.gamma(2, mu / 2),
        "MultinomialLogit": np.where(binary, rng.integers(1, 3, size=len(x)), 0),
    }


@pytest.mark.parametrize("name", list(data()[1]))
@pytest.mark.parametrize("intercept", [True, False])
def test_models(name, intercept):
    x, responses = data()
    y = responses[name]
    options = {"dispersion": 0.5} if name == "NegativeBinomial" else {}
    model = getattr(pe, name)(fit_intercept=intercept, **options).fit(x, y)
    assert model.n_evaluations_ > 0
    assert model.optimizer_name_ == "L_BFGS"
    assert model.converged_ and model.gradient_norm_ <= model.tolerance
    assert model.predict(x).shape == y.shape
    assert np.isfinite(model.score(x, y))
    p = (x.shape[1] + intercept) * (2 if name == "MultinomialLogit" else 1)
    assert model.params_.shape == (p,)
    assert model.summary().shape == (p, 4)
    assert np.isfinite(model.summary(covariance_type="robust")).all()
    if hasattr(model, "predict_proba"):
        np.testing.assert_allclose(model.predict_proba(x).sum(axis=1), 1)
    model.inference = False
    model.fit(x, y)
    assert model.std_errors_ is None and model.robust_covariance_ is None
    with pytest.raises(ValueError, match="Inference"):
        model.summary()


@pytest.mark.parametrize("name", list(data()[1]))
def test_against_statsmodels(name):
    sm = pytest.importorskip("statsmodels.api")
    x, responses = data()
    design = sm.add_constant(x)
    y = responses[name]
    options = {"dispersion": 0.5} if name == "NegativeBinomial" else {}
    model = getattr(pe, name)(**options).fit(x, y)
    if name == "MultinomialLogit":
        expected = sm.MNLogit(y, design).fit(disp=False)
        np.testing.assert_allclose(
            model.predict_proba(x), expected.predict(), atol=1e-6
        )
    else:
        families = {
            "OLS": sm.families.Gaussian(),
            "Logit": sm.families.Binomial(),
            "Probit": sm.families.Binomial(link=sm.families.links.Probit()),
            "Poisson": sm.families.Poisson(),
            "GammaRegression": sm.families.Gamma(link=sm.families.links.Log()),
            "NegativeBinomial": sm.families.NegativeBinomial(alpha=0.5),
        }
        expected = sm.GLM(y, design, family=families[name]).fit(tol=1e-12)
        mean = (
            model.predict_proba(x)[:, 1]
            if hasattr(model, "predict_proba")
            else model.predict(x)
        )
        np.testing.assert_allclose(mean, expected.predict(), atol=1e-6, rtol=1e-6)

    np.testing.assert_allclose(model.params_, expected.params.T.ravel(), atol=1e-6)
    np.testing.assert_allclose(model.std_errors_, expected.bse.T.ravel(), atol=1e-6)


def test_label_order_and_robust_multinomial_covariance():
    x, targets = data()
    codes = targets["MultinomialLogit"]
    y = np.array(["alpha", "bravo", "charlie"])[codes]
    model = pe.MultinomialLogisticRegression().fit(x, y)
    np.testing.assert_array_equal(model.classes_, np.unique(y))
    probs = model.predict_proba(x)
    np.testing.assert_array_equal(
        model.predict(x), model.classes_[probs.argmax(axis=1)]
    )
    scores = (np.eye(3)[codes] - probs)[:, 1:, None] * np.column_stack(
        (np.ones(len(y)), x)
    )[:, None, :]
    scores = scores.reshape(len(y), -1)
    inv = model.covariance_
    np.testing.assert_allclose(
        model.robust_covariance_, inv @ (scores.T @ scores) @ inv.T
    )


def test_extreme_probit_and_logit():
    x = np.array([[-100.0], [100.0]])
    y = np.array([1.0, 0.0])
    for model in (pe.Probit(), pe.Logit()):
        loss, gradient = model._loss_and_gradient(x, y, np.ones(1))
        assert np.isfinite(loss) and np.isfinite(gradient).all()
        h = 1e-5
        diff = [
            model._loss_and_gradient(x, y, np.array([1 + s * h]))[0] for s in (1, -1)
        ]
        np.testing.assert_allclose(gradient[0], (diff[0] - diff[1]) / (2 * h))


def test_custom_optimizer_and_stopping_diagnostics():
    x, targets = data()
    model = pe.OLS(optimizer=pe.GradientDescent(maxIterations=1)).fit(x, targets["OLS"])
    assert not model.converged_
    assert model.optimizer_name_ == "GradientDescent"
    with pytest.raises(ValueError, match="alpha"):
        pe.Logit(optimizer=pe.Adam(), alpha=0.1)


@pytest.mark.parametrize(
    ("cls", "y"),
    [
        (pe.Probit, [2, 0]),
        (pe.Poisson, [-1, 1]),
        (pe.GammaRegression, [1, 0]),
        (pe.MultinomialLogit, ["x", "x"]),
        (pe.NegativeBinomial, [0, 0]),
    ],
)
def test_response_validation(cls, y):
    with pytest.raises(ValueError):
        cls().fit(np.ones((2, 1)), y)
