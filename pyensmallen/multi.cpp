#include "utils.hpp"
#include <pybind11/stl.h>

using py::arg;

namespace {
struct Criterion
{
  std::function<double(py::array_t<double>)> fn;
  double Evaluate(const arma::mat& x)
  {
    return fn(py::array_t<double>(x.n_elem, x.memptr()));
  }
};

template<typename Solver>
void bindDecomposition(py::module_& m, const char* name)
{
  py::class_<Solver>(m, name,
      "Minimize two scalar objectives. Return (population, values) with one row per candidate.")
      .def(py::init([](size_t n, size_t generations, size_t neighbors, double lo, double hi) {
        if (n < 4 || neighbors < 2 || neighbors >= n || !(lo < hi))
          throw py::value_error("expected ordered bounds, populationSize >= 4 and 2 <= neighborSize < populationSize");
        return new Solver(n, generations, 1., 0.9, neighbors, 20., 0.5, 2, 1e-10, lo, hi);
      }), arg("populationSize") = 100, arg("maxGenerations") = 500,
          arg("neighborSize") = 20, arg("lowerBound") = 0., arg("upperBound") = 1.)
      .def("optimize", [](const Solver& settings,
                           const std::vector<std::function<double(py::array_t<double>)>>& objectives,
                           const Array& initial) {
        if (objectives.size() != 2)
          throw py::value_error("expected a sequence of two scalar objectives");
        auto terms = std::make_tuple(Criterion{objectives[0]}, Criterion{objectives[1]});
        arma::mat point = copyVector(initial);
        // The native solver expands scalar bounds to the input dimension.
        Solver opt(settings);
#if ENS_VERSION_MAJOR < 3
        // In 2.x extra arguments are silently accepted as callbacks.
        opt.Optimize(terms, point);
        const arma::cube& values = opt.ParetoFront();
        const arma::cube& points = opt.ParetoSet();
#else
        arma::cube values, points;
        opt.Optimize(terms, point, values, points);
#endif
        return py::make_tuple(
            py::array_t<double>({points.n_slices, points.n_rows}, points.memptr()),
            py::array_t<double>({values.n_slices, values.n_rows}, values.memptr()));
      }, arg("objectives"), arg("initial_point"));
}
} // namespace

void bindMulti(py::module_& m)
{
  bindDecomposition<ens::DefaultMOEAD>(m, "MOEAD");
  m.attr("DefaultMOEAD") = m.attr("MOEAD");
  bindDecomposition<ens::BBSMOEAD>(m, "BBSMOEAD");
  bindDecomposition<ens::DirichletMOEAD>(m, "DirichletMOEAD");
}
