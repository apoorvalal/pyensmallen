#include "first_order.hpp"

using py::arg;

template<typename T>
void adaptiveStep(py::module_& m, const char* name, double step, double eps)
{
  stochastic<T>(m, name, "First-order descent with coordinate-wise learning rates.")
      .def(py::init<double, size_t, double, size_t, double, bool, bool, bool>(),
           arg("stepSize") = step, arg("batchSize") = 32, arg("eps") = eps,
           arg("maxIterations") = 100000, arg("tolerance") = 1e-5,
           arg("shuffle") = true, arg("resetPolicy") = true, arg("exactObjective") = false)
      .def_property("epsilon", [](T& t) { return t.Epsilon(); },
                    [](T& t, double v) { t.Epsilon() = v; });
}

template<typename T, typename Policy>
void momentum(py::module_& m, const char* name)
{
  stochastic<T>(m, name, "Stochastic gradient descent with momentum.")
      .def(py::init([](double step, size_t batch, double momentum, size_t limit,
                       double tol, bool shuffle) {
        return new T(step, batch, limit, tol, shuffle, Policy(momentum));
      }), arg("stepSize") = 0.01, arg("batchSize") = 32, arg("momentum") = 0.5,
          arg("maxIterations") = 100000, arg("tolerance") = 1e-5, arg("shuffle") = true);
}

void bindDescent(py::module_& m)
{
  descent<ens::GradientDescent>(m, "GradientDescent", "Full-batch gradient descent.")
      .def(py::init<double, size_t, double>(), arg("stepSize") = 0.01,
           arg("maxIterations") = 100000, arg("tolerance") = 1e-5);
  stochastic<ens::StandardSGD>(m, "SGD", "Stochastic gradient descent.")
      .def(py::init<double, size_t, size_t, double, bool>(),
           arg("stepSize") = 0.01, arg("batchSize") = 32,
           arg("maxIterations") = 100000, arg("tolerance") = 1e-5, arg("shuffle") = true);
  m.attr("StandardSGD") = m.attr("SGD");
  momentum<ens::MomentumSGD, ens::MomentumUpdate>(m, "MomentumSGD");
  momentum<ens::NesterovMomentumSGD, ens::NesterovMomentumUpdate>(m, "NesterovMomentumSGD");
  stochastic<ens::QHSGD>(m, "QHSGD", "Quasi-hyperbolic momentum SGD.")
      .def(py::init([](double step, size_t batch, double v, double momentum,
                       size_t limit, double tol, bool shuffle) {
        return new ens::QHSGD(step, batch, limit, tol, shuffle, ens::QHUpdate(v, momentum));
      }), arg("stepSize") = 0.01, arg("batchSize") = 32, arg("v") = 0.7,
          arg("momentum") = 0.999, arg("maxIterations") = 100000,
          arg("tolerance") = 1e-5, arg("shuffle") = true);
  adaptiveStep<ens::AdaGrad>(m, "AdaGrad", 0.01, 1e-8);
  adaptiveStep<ens::AdaSqrt>(m, "AdaSqrt", 0.01, 1e-8);
  adaptiveStep<ens::SMORMS3>(m, "SMORMS3", 0.001, 1e-16);

  stochastic<ens::RMSProp>(m, "RMSProp", "Root mean square propagation.")
      .def(py::init<double, size_t, double, double, size_t, double, bool, bool, bool>(),
           arg("stepSize") = 0.01, arg("batchSize") = 32, arg("alpha") = 0.99,
           arg("eps") = 1e-8, arg("maxIterations") = 100000, arg("tolerance") = 1e-5,
           arg("shuffle") = true, arg("resetPolicy") = true, arg("exactObjective") = false);
  stochastic<ens::AdaDelta>(m, "AdaDelta", "AdaDelta adaptive learning rates.")
      .def(py::init<double, size_t, double, double, size_t, double, bool, bool, bool>(),
           arg("stepSize") = 1.0, arg("batchSize") = 32, arg("rho") = 0.95,
           arg("eps") = 1e-6, arg("maxIterations") = 100000, arg("tolerance") = 1e-5,
           arg("shuffle") = true, arg("resetPolicy") = true, arg("exactObjective") = false);
  stochastic<ens::WNGrad>(m, "WNGrad", "Adaptive gradient descent using weight normalization.")
      .def(py::init<double, size_t, size_t, double, bool, bool, bool>(),
           arg("stepSize") = 0.562, arg("batchSize") = 32, arg("maxIterations") = 100000,
           arg("tolerance") = 1e-5, arg("shuffle") = true,
           arg("resetPolicy") = true, arg("exactObjective") = false);

#if defined(ENSMALLEN_DELTA_BAR_DELTA_HPP) && defined(ENSMALLEN_MOMENTUM_DELTA_BAR_DELTA_HPP)
  descent<ens::DeltaBarDelta>(m, "DeltaBarDelta", "Delta-bar-delta gradient descent.")
      .def(py::init<double, size_t, double, double, double, double, double, bool>(),
           arg("stepSize") = 1.0, arg("maxIterations") = 100000,
           arg("tolerance") = 1e-5, arg("kappa") = 0.2, arg("phi") = 0.2,
           arg("theta") = 0.5, arg("minStepSize") = 1e-8, arg("resetPolicy") = true);
  descent<ens::MomentumDeltaBarDelta>(m, "MomentumDeltaBarDelta",
                                      "Delta-bar-delta gradient descent with momentum.")
      .def(py::init<double, size_t, double, double, double, double, double, bool>(),
           arg("stepSize") = 1.0, arg("maxIterations") = 100000,
           arg("tolerance") = 1e-5, arg("kappa") = 0.2, arg("phi") = 0.8,
           arg("momentum") = 0.5, arg("minGain") = 1e-8, arg("resetPolicy") = true);
#endif
}
