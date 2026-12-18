"""Exercise the public optimizer API on small deterministic objectives."""

import numpy as np
import pytest

import pyensmallen as pe


def quadratic(x, grad):
    grad[:] = x
    return 0.5 * (x @ x)


FIRST_ORDER = [
    "SGD",
    "MomentumSGD",
    "NesterovMomentumSGD",
    "QHSGD",
    "GradientDescent",
    "AdaGrad",
    "AdaSqrt",
    "SMORMS3",
    "RMSProp",
    "AdaDelta",
    "WNGrad",
    "Adam",
    "AdaMax",
    "AMSGrad",
    "OptimisticAdam",
    "Nadam",
    "NadaMax",
    "AdaBelief",
    "FTML",
    "SWATS",
    "Yogi",
    "AdaBound",
    "AMSBound",
    "Padam",
    "QHAdam",
    "Katyusha",
    "KatyushaProximal",
    "SVRG",
    "SVRG_BB",
    "SARAH",
    "SARAH_Plus",
    "IQN",
    "DemonAdam",
    "DemonAdaMax",
    "DemonAMSGrad",
    "DemonNadam",
    "DemonNadaMax",
    "DemonOptimisticAdam",
    "DemonSGD",
    "Eve",
    "SGDR",
    "SnapshotSGDR",
    "SPALeRASGD",
    "BigBatchSGD",
    "Lookahead",
    "CyclicCD",
    "RandomCD",
    "GreedyCD",
]


@pytest.mark.parametrize("name", FIRST_ORDER)
def test_quadratic(name):
    start = np.array([1.0, 0.0, -2.0, -1.0, 3.0])[::2]
    solver = getattr(pe, name)(maxIterations=100)
    result = solver.optimize(quadratic, start)
    np.testing.assert_array_equal(start, [1, -2, 3])
    assert result.shape == start.shape
    assert np.linalg.norm(result) < np.linalg.norm(start)


@pytest.mark.parametrize(
    "name", ["DeltaBarDelta", "MomentumDeltaBarDelta", "FBS", "FASTA", "FISTA"]
)
def test_recent_solvers(name):
    if not hasattr(pe, name):
        pytest.skip("not in the installed ensmallen headers")
    x = np.array([2.0, -1.0])
    if name in ("FBS", "FASTA", "FISTA"):

        def shifted(params, grad):
            grad[:] = params - [1.0, -0.05]
            return 0.5 * (grad @ grad)

        kwargs = {"stepSize": 0.3} if name == "FBS" else {}
        solver = getattr(pe, name)(l1=0.1, **kwargs)
        np.testing.assert_allclose(solver.optimize(shifted, x), [0.9, 0.0], atol=5e-5)
    else:
        result = getattr(pe, name)(maxIterations=100).optimize(quadratic, x)
        assert np.linalg.norm(result) < np.linalg.norm(x)


def test_sgd_uses_partial_batches_and_reproducible_shuffles():
    def train(seed):
        batches = []

        def loss(x, grad, indices):
            batches.append(indices)
            grad[:] = len(indices) * x
            return len(indices) * (x @ x) / 2

        opt = pe.SGD(stepSize=0.1, batchSize=3, maxIterations=14)
        result = opt.optimize_batches(loss, [1.0, 2.0], n_samples=7, seed=seed)
        # ensmallen 2.x applies stepSize to the batch sum. 3.x divides it
        # by the batch size before updating the parameters.
        scale = (0.7**2 * 0.9) ** 2 if pe._native._old_sgd_steps else 0.9**6
        np.testing.assert_allclose(result, scale * np.array([1.0, 2.0]))
        assert [len(b) for b in batches] == [3, 3, 1, 3, 3, 1]
        rows = np.concatenate(batches).reshape(2, 7)
        for epoch in rows:
            np.testing.assert_array_equal(np.sort(epoch), np.arange(7))
        return rows

    np.testing.assert_array_equal(train(3), train(3))
    assert not np.array_equal(train(3), train(7))


def test_invalid_inputs():
    for x in (np.ones((2, 2)), [], [np.nan], [np.inf]):
        with pytest.raises(ValueError):
            pe.LBFGS().optimize(quadratic, x)
    with pytest.raises(ValueError):
        pe.Adam(batchSize=0).optimize(quadratic, [1.0])
    with pytest.raises(ValueError):
        pe.SGD().optimize_batches(lambda *args: 0.0, [1.0], n_samples=0)
    with pytest.raises(ValueError):
        pe.FrankWolfe(1.0, np.ones(2)).optimize(quadratic, [1.0])
    with pytest.raises(ValueError):
        pe.L_BFGS(0, 50).optimize(quadratic, [1.0])
    with pytest.raises(ValueError):
        pe.GridSearch().optimize(sum, [0, 1])


def test_callback_exception_propagates():
    def fail(x, g):
        raise RuntimeError("objective raised")

    with pytest.raises(RuntimeError, match="objective raised"):
        pe.Adam().optimize(fail, [1.0, 2.0])


@pytest.mark.parametrize(
    "name",
    [
        "SPSA",
        "CMAES",
        "ActiveCMAES",
        "IPOP_CMAES",
        "BIPOP_CMAES",
        "DE",
        "CNE",
        "PSO",
        "SA",
    ],
)
def test_derivative_free(name):
    kwargs = {"maxIterations": 12}
    if name in ("DE", "CNE"):
        kwargs = {"populationSize": 20, "maxGenerations": 3}
    elif name == "PSO":
        kwargs.update(horizonSize=6)
    elif name == "SA":
        kwargs.update(initMoves=5)
    result = getattr(pe, name)(**kwargs).optimize(lambda x: x @ x, [0.4, 0.3])
    assert result.shape == (2,) and np.isfinite(result).all()


def test_grid_and_equality():
    target = np.array([1, 3])
    result = pe.GridSearch().optimize(lambda x: np.sum((x - target) ** 2), [3, 5])
    np.testing.assert_array_equal(result, target)

    def constraint(x, g):
        g[:] = 1
        return x.sum() - 1

    solution = pe.AugLagrangian().optimize(quadratic, [1.0, -2.0], [constraint])
    np.testing.assert_allclose(solution, [0.5, 0.5], atol=1e-5)


def test_semidefinite_program():
    cost = np.diag([1.0, 2.0])
    expected = np.diag([1.0, 0.0])
    problem = cost, [np.eye(2)], [1.0]
    solution = pe.PrimalDualSolver().optimize(*problem)
    np.testing.assert_allclose(solution, expected, atol=1e-6)
    factor = pe.LRSDP().optimize(*problem, initial_factor=[[0.5], [0.5]])
    np.testing.assert_allclose(factor @ factor.T, expected, atol=1e-6)


def test_parallel_sgd_least_squares():
    solution = pe.ParallelSGD(stepSize=0.25, tolerance=1e-14).optimize(
        np.eye(2), [2.0, 1.0], [0.0, 0.0]
    )
    np.testing.assert_allclose(solution, [2.0, 1.0], atol=1e-6)


@pytest.mark.parametrize("name", ["MOEAD", "BBSMOEAD", "DirichletMOEAD"])
def test_multiple_objectives(name):
    solver = getattr(pe, name)(populationSize=12, maxGenerations=3, neighborSize=4)
    objectives = [lambda x: x @ x, lambda x: (x - 1) @ (x - 1)]
    points, values = solver.optimize(objectives, [0.5, 0.5])
    assert points.shape == (12, 2)
    np.testing.assert_allclose(values, [[f(x) for f in objectives] for x in points])
