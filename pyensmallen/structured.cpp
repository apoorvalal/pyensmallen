#include "utils.hpp"
#include <pybind11/stl.h>

using py::arg;

// Coordinate descent indexes columns of a row parameter matrix.
struct Coordinates
{
  DifferentiableFunction fn;
  size_t count;

  size_t NumFeatures() const { return count; }
  double Evaluate(const arma::mat& x) { return DifferentiableFunctionWrapper(fn).Evaluate(x); }
  void PartialGradient(const arma::mat& x, size_t i, arma::sp_mat& grad) const
  {
    arma::mat all;
    DifferentiableFunctionWrapper(fn).Gradient(x, all);
    grad.zeros(x.n_rows, x.n_cols);
    grad(i) = all(i);
  }
};

template<typename T>
void coordinate(py::module_& m, const char* name)
{
  py::class_<T>(m, name, "Coordinate descent using the supplied gradient.")
      .def(py::init([](double step, size_t limit, double tol, size_t interval) {
        if (!interval) throw py::value_error("updateInterval must be positive");
        return new T(step, limit, tol, interval);
      }), arg("stepSize") = 0.01, arg("maxIterations") = 100000,
          arg("tolerance") = 1e-5, arg("updateInterval") = 1000)
      .def("optimize", [](T& opt, DifferentiableFunction fn, const Array& initial) {
        arma::mat point = copyVector(initial).t();
        Coordinates f{std::move(fn), point.n_elem};
        opt.Optimize(f, point);
        return py::array_t<double>(point.n_elem, point.memptr());
      }, arg("objective"), arg("initial_point"));
}

struct Equalities : DifferentiableFunctionWrapper
{
  Equalities(DifferentiableFunction fn, const std::vector<DifferentiableFunction>& constraints)
      : DifferentiableFunctionWrapper(std::move(fn))
  {
    if (constraints.empty()) throw py::value_error("provide at least one equality");
    for (auto& f : constraints) terms.emplace_back(f);
  }
  size_t NumConstraints() const { return terms.size(); }
  double EvaluateConstraint(size_t i, const arma::mat& x) { return terms.at(i).Evaluate(x); }
  void GradientConstraint(size_t i, const arma::mat& x, arma::mat& grad)
  {
    terms.at(i).Gradient(x, grad);
  }
  std::vector<DifferentiableFunctionWrapper> terms;
};

void bindStructured(py::module_& m)
{
  coordinate<ens::CyclicCD>(m, "CyclicCD");
  coordinate<ens::RandomCD>(m, "RandomCD");
  coordinate<ens::GreedyCD>(m, "GreedyCD");
  m.attr("CD") = m.attr("RandomCD");
  py::class_<ens::AugLagrangian>(m, "AugLagrangian",
      "Minimize with equality constraints c(params, gradient) = 0.")
      .def(py::init<size_t>(), arg("maxIterations") = 1000)
      .def("optimize", [](ens::AugLagrangian& solver, DifferentiableFunction fn,
                          const Array& initial, const std::vector<DifferentiableFunction>& constraints) {
        Equalities objective(std::move(fn), constraints);
        return optimizeVector(solver, objective, initial);
      }, arg("objective"), arg("initial_point"), arg("constraints"));
}
