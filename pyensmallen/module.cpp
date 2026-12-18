#include "utils.hpp"
#include "newton_type.hpp"
#include "constrained.hpp"

void bindAdaptive(py::module_&);
void bindDescent(py::module_&);
void bindAdvanced(py::module_&);
void bindSearch(py::module_&);
void bindStructured(py::module_&);
void bindMatrix(py::module_&);
void bindMulti(py::module_&);

namespace py = pybind11;

PYBIND11_MODULE(_pyensmallen, m)
{
  m.attr("_version") = ens::version::as_string();
#ifdef ENS_USE_OPENMP
  m.attr("_openmp") = true;
#else
  m.attr("_openmp") = false;
#endif
#if ENS_VERSION_MAJOR < 3 || defined(ENS_OLD_SEPARABLE_STEP_BEHAVIOR)
  m.attr("_old_sgd_steps") = true;
#else
  m.attr("_old_sgd_steps") = false;
#endif
  const char* lbfgs_doc =
      "Limited-memory BFGS optimizer for smooth objectives.\n\n"
      "Use this optimizer for differentiable full-batch objectives where a\n"
      "quasi-Newton method is appropriate. The objective callable must accept\n"
      "a parameter vector and a writable gradient vector, and return the scalar\n"
      "objective value.";
  const char* fw_doc =
      "Frank-Wolfe optimizer over an L_p ball constraint.\n\n"
      "This optimizer is useful for smooth constrained problems, including\n"
      "ridge-like and lasso-like feasible regions expressed as norm balls.";
  const char* simplex_fw_doc =
      "Frank-Wolfe optimizer specialized to simplex constraints.\n\n"
      "Use this optimizer when parameters must be nonnegative and sum to one,\n"
      "for example in balancing-weight or synthetic-control style problems.";
  const char* optimize_doc =
      "Optimize an objective from the provided starting point.\n\n"
      "Parameters\n"
      "----------\n"
      "objective : callable\n"
      "    Callable with signature ``objective(params, gradient)``. The callable\n"
      "    should write the gradient in place and return the scalar objective.\n"
      "initial_point : ndarray\n"
      "    Initial parameter vector.\n\n"
      "Returns\n"
      "-------\n"
      "ndarray\n"
      "    Optimized parameter vector.";

  // L-BFGS (Newton-type) optimizer
  py::class_<PyL_BFGS>(m, "L_BFGS", lbfgs_doc)
      .def(py::init<>(), "Construct an L-BFGS optimizer with default settings.")
      .def(py::init<size_t, size_t>(), py::arg("numBasis"),
           py::arg("maxIterations"),
           "Construct an L-BFGS optimizer with explicit memory and iteration limits.")
      .def(py::init<size_t, size_t, double, double, double, double, size_t>(),
           py::arg("numBasis"), py::arg("maxIterations"),
           py::arg("armijoConstant"), py::arg("wolfe"),
           py::arg("minGradientNorm"), py::arg("factr"),
           py::arg("maxLineSearchTrials"),
           "Construct an L-BFGS optimizer with explicit line-search controls.")
      .def(py::init<size_t, size_t, double, double, double, double, size_t,
                    double, double>(),
           py::arg("numBasis"), py::arg("maxIterations"),
           py::arg("armijoConstant"), py::arg("wolfe"),
           py::arg("minGradientNorm"), py::arg("factr"),
           py::arg("maxLineSearchTrials"), py::arg("minStep"),
           py::arg("maxStep"),
           "Construct an L-BFGS optimizer with explicit step-size bounds.")
      .def_property("numBasis", &PyL_BFGS::getNumBasis, &PyL_BFGS::setNumBasis,
                    "Number of correction vectors retained in memory.")
      .def_property("maxIterations", &PyL_BFGS::getMaxIterations,
                    &PyL_BFGS::setMaxIterations,
                    "Maximum number of optimizer iterations.")
      .def_property("armijoConstant", &PyL_BFGS::getArmijoConstant,
                    &PyL_BFGS::setArmijoConstant,
                    "Armijo line-search constant.")
      .def_property("wolfe", &PyL_BFGS::getWolfe, &PyL_BFGS::setWolfe,
                    "Wolfe curvature constant.")
      .def_property("minGradientNorm", &PyL_BFGS::getMinGradientNorm,
                    &PyL_BFGS::setMinGradientNorm,
                    "Termination tolerance based on gradient norm.")
      .def_property("factr", &PyL_BFGS::getFactr, &PyL_BFGS::setFactr,
                    "Relative objective tolerance used by the optimizer.")
      .def_property("maxLineSearchTrials", &PyL_BFGS::getMaxLineSearchTrials,
                    &PyL_BFGS::setMaxLineSearchTrials,
                    "Maximum number of line-search attempts per iteration.")
      .def_property("minStep", &PyL_BFGS::getMinStep, &PyL_BFGS::setMinStep,
                    "Lower bound on the line-search step size.")
      .def_property("maxStep", &PyL_BFGS::getMaxStep, &PyL_BFGS::setMaxStep,
                    "Upper bound on the line-search step size.")
      .def("optimize", &PyL_BFGS::Optimize,
           py::arg("objective"), py::arg("initial_point"), optimize_doc);

  // FrankWolfe - constrained optimization
  py::class_<PyFrankWolfe>(m, "FrankWolfe", fw_doc)
      .def(py::init<double, size_t, double>(),
           py::arg("p") = 2.0,
           py::arg("max_iterations") = 100000,
           py::arg("tolerance") = 1e-10,
           "Construct a Frank-Wolfe optimizer over an L_p ball.")
      .def(py::init<double, Array, size_t, double>(),
           py::arg("p"),
           py::arg("lambda"),
           py::arg("max_iterations") = 100000,
           py::arg("tolerance") = 1e-10,
           "Construct a Frank-Wolfe optimizer with coordinate-wise radius limits.")
      .def("get_max_iterations", &PyFrankWolfe::getMaxIterations,
           "Return the maximum number of iterations.")
      .def("set_max_iterations", &PyFrankWolfe::setMaxIterations,
           py::arg("max_iterations"),
           "Set the maximum number of iterations.")
      .def("get_tolerance", &PyFrankWolfe::getTolerance,
           "Return the optimization tolerance.")
      .def("set_tolerance", &PyFrankWolfe::setTolerance, py::arg("tolerance"),
           "Set the optimization tolerance.")
      .def("optimize", &PyFrankWolfe::Optimize,
           py::arg("objective"), py::arg("initial_point"), optimize_doc);

  // SimplexFrankWolfe - simplex constrained optimization
  py::class_<PySimplexFrankWolfe>(m, "SimplexFrankWolfe", simplex_fw_doc)
      .def(py::init<size_t, double>(),
           py::arg("maxIterations") = 100000,
           py::arg("tolerance") = 1e-10,
           "Construct a simplex-constrained Frank-Wolfe optimizer.")
      .def_property("maxIterations",
                    &PySimplexFrankWolfe::getMaxIterations,
                    &PySimplexFrankWolfe::setMaxIterations,
                    "Maximum number of optimizer iterations.")
      .def_property("tolerance",
                    &PySimplexFrankWolfe::getTolerance,
                    &PySimplexFrankWolfe::setTolerance,
                    "Optimization tolerance.")
      .def("optimize", &PySimplexFrankWolfe::Optimize,
           py::arg("objective"), py::arg("initial_point"), optimize_doc);

  m.def("_normal_cdf", py::vectorize([](double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
  }));
  bindAdaptive(m);
  bindDescent(m);
  bindAdvanced(m);
  bindSearch(m);
  bindStructured(m);
  bindMatrix(m);
  bindMulti(m);
}
