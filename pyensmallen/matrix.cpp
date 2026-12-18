#include "utils.hpp"
#include <pybind11/stl.h>

using py::arg;
using SDP = ens::SDP<arma::mat>;

namespace {
arma::mat matrix(const Array& data)
{
  if (data.ndim() != 2 || !data.size())
    throw py::value_error("expected a nonempty matrix");
  arma::mat result = arma::mat(data.data(), data.shape(1), data.shape(0)).t();
  if (!result.is_finite()) throw py::value_error("expected finite matrix entries");
  return result;
}

py::array_t<double> asArray(const arma::mat& m)
{
  arma::mat transposed = m.t();
  return py::array_t<double>({m.n_rows, m.n_cols}, transposed.memptr());
}

void setProblem(SDP& problem, const Array& cost, const std::vector<Array>& constraints,
                const Array& rhs)
{
  problem.C() = matrix(cost);
  if (!problem.C().is_symmetric(1e-10))
    throw py::value_error("cost must be symmetric");
  problem.DenseB() = copyVector(rhs);
  if (constraints.size() != problem.DenseB().n_elem)
    throw py::value_error("expected one right-hand side per constraint");
  for (size_t i = 0; i < constraints.size(); ++i)
  {
    auto a = matrix(constraints[i]);
    if (a.n_rows != problem.N() || !a.is_symmetric(1e-10))
      throw py::value_error("constraints must be symmetric and match the cost matrix");
    problem.DenseA()[i] = std::move(a);
  }
}

struct LowRank
{
  size_t limit;
  explicit LowRank(size_t iterations) : limit(iterations) {}
};

// Keep Python and the GIL entirely outside ParallelSGD's OpenMP region.
// Each observation contributes a sparse gradient for least squares.
struct LeastSquares
{
  arma::mat x;
  arma::vec y;
  size_t NumFunctions() const { return y.n_elem; }

  double Evaluate(const arma::mat& b) const
  {
    return Evaluate(b, 0, NumFunctions());
  }

  double Evaluate(const arma::mat& b, size_t first, size_t count) const
  {
    const size_t last = first + count - 1;
    arma::vec residual = x.rows(first, last) * b - y.rows(first, last);
    return 0.5 * arma::dot(residual, residual);
  }

  void Gradient(const arma::mat& b, size_t i, arma::sp_mat& g, size_t) const
  {
    double residual = arma::dot(x.row(i), b) - y[i];
    g = arma::sp_mat(residual * x.row(i).t());
  }
};

struct ParallelLeastSquares
{
  size_t limit, share;
  double step, tol;
  bool shuffle;

  ParallelLeastSquares(double step, size_t limit, size_t share, double tol, bool shuffle)
    : limit(limit), share(share), step(step), tol(tol), shuffle(shuffle) {}

  py::array_t<double> optimize(const Array& x, const Array& y, const Array& initial)
  {
    LeastSquares f{matrix(x), copyVector(y)};
    arma::mat b = copyVector(initial);
    if (b.n_elem != f.x.n_cols || f.y.n_elem != f.x.n_rows)
      throw py::value_error("X, y and initial_point must have matching dimensions");
    size_t threads = 1;
#ifdef ENS_USE_OPENMP
    threads = omp_get_max_threads();
#endif
    size_t rows = share ? share : (f.NumFunctions() + threads - 1) / threads;
    ens::ParallelSGD<> solver(limit, rows, tol, shuffle, ens::ConstantStep(step));
    {
      py::gil_scoped_release release;
      solver.Optimize(f, b);
    }
    return py::array_t<double>(b.n_elem, b.memptr());
  }
};
} // namespace

void bindMatrix(py::module_& m)
{
  py::class_<ens::PrimalDualSolver>(m, "PrimalDualSolver",
      "Solve min trace(C X) with trace(A[i] X) = b[i] and X positive semidefinite.")
      .def(py::init<size_t, double, double, double, double>(), arg("maxIterations") = 1000,
           arg("tau") = 0.99, arg("normXzTol") = 1e-7, arg("primalInfeasTol") = 1e-7,
           arg("dualInfeasTol") = 1e-7)
      .def("optimize", [](ens::PrimalDualSolver& solver, const Array& cost,
                          const std::vector<Array>& constraints, const Array& rhs) {
        if (cost.ndim() != 2 || cost.shape(0) != cost.shape(1) || !cost.size())
          throw py::value_error("expected square cost matrix");
        SDP problem(cost.shape(0), 0, constraints.size());
        setProblem(problem, cost, constraints, rhs);
        arma::mat x = problem.GetInitialPoint();
        solver.Optimize(problem, x);
        return asArray(x);
      }, arg("cost"), arg("constraints"), arg("rhs"));

  py::class_<LowRank>(m, "LRSDP",
      "Solve a dense SDP in factored form. Returns a factor R such that X = R @ R.T.")
      .def(py::init<size_t>(), arg("maxIterations") = 1000)
      .def("optimize", [](LowRank& opt, const Array& cost, const std::vector<Array>& constraints,
                          const Array& rhs, const Array& initial) {
        arma::mat factor = matrix(initial);
        if (cost.ndim() != 2 || cost.shape(0) != cost.shape(1) ||
            size_t(cost.shape(0)) != factor.n_rows || factor.n_cols > factor.n_rows)
          throw py::value_error("expected an n-by-n cost and n-by-r initial factor, r <= n");
        ens::LRSDP<SDP> solver(0, constraints.size(), factor, opt.limit);
        setProblem(solver.SDP(), cost, constraints, rhs);
        solver.Optimize(factor);
        return asArray(factor);
      }, arg("cost"), arg("constraints"), arg("rhs"), arg("initial_factor"));

  py::class_<ParallelLeastSquares>(m, "ParallelSGD",
      "Least-squares SGD using native sparse gradients. Parallelism requires an OpenMP build.")
      .def(py::init<double, size_t, size_t, double, bool>(), arg("stepSize") = 0.01,
           arg("maxIterations") = 1000, arg("threadShareSize") = 0,
           arg("tolerance") = 1e-5, arg("shuffle") = true)
      .def("optimize", &ParallelLeastSquares::optimize, arg("X"), arg("y"), arg("initial_point"));
}
