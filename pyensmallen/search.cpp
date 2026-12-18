#include "first_order.hpp"
#include <pybind11/stl.h>

using py::arg;

struct ScalarObjective
{
  std::function<double(py::array_t<double>)> value;
  size_t NumFunctions() const { return 1; }
  void Shuffle() {}
  double Evaluate(const arma::mat& x)
  {
    return value(py::array_t<double>(x.n_elem, x.memptr()));
  }
  double Evaluate(const arma::mat& x, size_t, size_t) { return Evaluate(x); }
};

template<typename T>
py::class_<T> search(py::module_& m, const char* name, const char* doc)
{
  py::class_<T> cls(m, name, doc);
  cls.def("optimize", [](T& solver, std::function<double(py::array_t<double>)> fn,
                         const Array& initial) {
    ScalarObjective objective{std::move(fn)};
    return optimizeVector(solver, objective, initial);
  }, arg("objective"), arg("initial_point"), "Minimize a scalar objective(params) without derivatives.");
  return cls;
}

template<typename T>
void cma(py::module_& m, const char* name)
{
  search<T>(m, name, "Covariance matrix adaptation evolution strategy.")
      .def(py::init([](size_t population, size_t limit, double tolerance, double step) {
        if (population == 1) throw py::value_error("populationSize must be zero or at least two");
        return new T(population, ens::EmptyTransformation<>(), 1, limit, tolerance,
                     ens::FullSelection(), step);
      }), arg("populationSize") = 0, arg("maxIterations") = 1000,
          arg("tolerance") = 1e-5, arg("stepSize") = 0.0);
}

#if defined(ENSMALLEN_FISTA_FISTA_HPP) && defined(ENSMALLEN_FASTA_FASTA_HPP) && defined(ENSMALLEN_FBS_FBS_HPP)
ens::L1Penalty penalty(double l1)
{
  if (!(l1 >= 0) || !std::isfinite(l1))
    throw py::value_error("l1 must be finite and non-negative");
  return ens::L1Penalty(l1);
}
#endif

void bindSearch(py::module_& m)
{
  py::class_<ens::GridSearch>(m, "GridSearch", "Search a Cartesian product of categorical indices.")
      .def(py::init<>())
      .def("optimize", [](ens::GridSearch& solver, std::function<double(py::array_t<double>)> fn,
                          const std::vector<size_t>& sizes) {
        if (sizes.empty() || std::find(sizes.begin(), sizes.end(), 0) != sizes.end())
          throw py::value_error("category counts must be positive");
        ScalarObjective objective{std::move(fn)};
        arma::mat point;
        solver.Optimize(objective, point, std::vector<bool>(sizes.size(), true),
                        arma::Row<size_t>(sizes));
        return py::array_t<double>(point.n_elem, point.memptr());
      }, arg("objective"), arg("category_counts"));
  search<ens::SPSA>(m, "SPSA", "Simultaneous perturbation stochastic approximation.")
      .def(py::init<double, double, double, double, size_t, double>(),
           arg("alpha") = 0.602, arg("gamma") = 0.101, arg("stepSize") = 0.16,
           arg("evaluationStepSize") = 0.3, arg("maxIterations") = 100000,
           arg("tolerance") = 1e-5);
  search<ens::DE>(m, "DE", "Differential evolution.")
      .def(py::init<size_t, size_t, double, double, double>(),
           arg("populationSize") = 100, arg("maxGenerations") = 2000,
           arg("crossoverRate") = 0.6, arg("differentialWeight") = 0.8,
           arg("tolerance") = 1e-5);
  search<ens::CNE>(m, "CNE", "Conventional neuroevolution.")
      .def(py::init([](size_t n, size_t limit, double prob, double size, double frac, double tol) {
        if (!(frac > 0 && frac < 1) || frac * n < 2)
          throw py::value_error("selectPercent must retain at least two parents and allow offspring");
        return new ens::CNE(n, limit, prob, size, frac, tol);
      }),
           arg("populationSize") = 500, arg("maxGenerations") = 5000,
           arg("mutationProb") = 0.1, arg("mutationSize") = 0.02,
           arg("selectPercent") = 0.2, arg("tolerance") = 1e-5);
  search<ens::LBestPSO>(m, "PSO", "Local-best particle swarm optimization.")
      .def(py::init([](size_t n, double lo, double hi, size_t limit, size_t horizon, double tol) {
        if (n < 2 || !horizon || limit < horizon || !(lo < hi))
          throw py::value_error("PSO requires >=2 particles, ordered bounds and 0 < horizonSize <= maxIterations");
        return new ens::LBestPSO(n, lo, hi, limit, horizon, tol);
      }),
           arg("numParticles") = 64, arg("lowerBound") = 0.0, arg("upperBound") = 1.0,
           arg("maxIterations") = 3000, arg("horizonSize") = 350, arg("impTolerance") = 1e-10);
  m.attr("LBestPSO") = m.attr("PSO");
  search<ens::SA<>>(m, "SA", "Simulated annealing with exponential cooling.")
      .def(py::init([](size_t limit, double temp, size_t moves, double tolerance) {
        return new ens::SA<>(ens::ExponentialSchedule(), limit, temp, moves, 100, tolerance);
      }), arg("maxIterations") = 1000000, arg("initT") = 10000.0,
          arg("initMoves") = 1000, arg("tolerance") = 1e-5);
  cma<ens::CMAES<>>(m, "CMAES");
  cma<ens::ActiveCMAES<>>(m, "ActiveCMAES");
  cma<ens::IPOP_CMAES<>>(m, "IPOP_CMAES");
  cma<ens::BIPOP_CMAES<>>(m, "BIPOP_CMAES");

#if defined(ENSMALLEN_FISTA_FISTA_HPP) && defined(ENSMALLEN_FASTA_FASTA_HPP) && defined(ENSMALLEN_FBS_FBS_HPP)
  descent<ens::FBS<>>(m, "FBS", "Forward-backward splitting with an L1 penalty.")
      .def(py::init([](double l1, double step, size_t limit, double tol) {
        return new ens::FBS<>(penalty(l1), step, limit, tol);
      }), arg("l1") = 0.0, arg("stepSize") = 0.001,
          arg("maxIterations") = 10000, arg("tolerance") = 1e-10);
  smooth<ens::FISTA<>>(m, "FISTA", "Accelerated proximal descent with an L1 penalty.")
      .def(py::init([](double l1, size_t limit, double tol, bool estimate, double step) {
        return new ens::FISTA<>(penalty(l1), limit, tol, 50, 2.0, estimate, 10, step);
      }), arg("l1") = 0.0, arg("maxIterations") = 10000, arg("tolerance") = 1e-10,
          arg("estimateStepSize") = true, arg("maxStepSize") = 0.001);
  smooth<ens::FASTA<>>(m, "FASTA", "Adaptive proximal descent with an L1 penalty.")
      .def(py::init([](double l1, size_t limit, double tol, bool estimate, double step) {
        return new ens::FASTA<>(penalty(l1), limit, tol, 50, 2.0, 10, estimate, 10, step);
      }), arg("l1") = 0.0, arg("maxIterations") = 10000, arg("tolerance") = 1e-7,
          arg("estimateStepSize") = true, arg("maxStepSize") = 0.001);
#endif
}
