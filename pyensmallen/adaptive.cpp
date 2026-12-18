#include "first_order.hpp"

using py::arg;

template<typename T>
void adam(py::module_& m, const char* name, double eps = 1e-8)
{
  stochastic<T>(m, name, "Adaptive first-order optimizer with moment estimates.")
      .def(py::init<double, size_t, double, double, double, size_t, double,
                    bool, bool, bool>(),
           arg("stepSize") = 0.001, arg("batchSize") = 32, arg("beta1") = 0.9,
           arg("beta2") = 0.999, arg("eps") = eps, arg("maxIterations") = 100000,
           arg("tolerance") = 1e-5, arg("shuffle") = true,
           arg("resetPolicy") = true, arg("exactObjective") = false)
      .def_property("beta1", [](T& t) { return t.Beta1(); },
                    [](T& t, double v) { t.Beta1() = v; })
      .def_property("beta2", [](T& t) { return t.Beta2(); },
                    [](T& t, double v) { t.Beta2() = v; })
      .def_property("epsilon", [](T& t) { return t.Epsilon(); },
                    [](T& t, double v) { t.Epsilon() = v; });
}

template<typename T>
void bounded(py::module_& m, const char* name)
{
  stochastic<T>(m, name, "Adaptive descent with dynamic learning-rate bounds.")
      .def(py::init<double, size_t, double, double, double, double, double,
                    size_t, double, bool, bool, bool>(),
           arg("stepSize") = 0.001, arg("batchSize") = 32, arg("finalLr") = 0.1,
           arg("gamma") = 0.001, arg("beta1") = 0.9, arg("beta2") = 0.999,
           arg("eps") = 1e-8, arg("maxIterations") = 100000,
           arg("tolerance") = 1e-5, arg("shuffle") = true,
           arg("resetPolicy") = true, arg("exactObjective") = false);
}

void bindAdaptive(py::module_& m)
{
  adam<ens::Adam>(m, "Adam");
  adam<ens::AdaMax>(m, "AdaMax");
  adam<ens::AMSGrad>(m, "AMSGrad");
  adam<ens::OptimisticAdam>(m, "OptimisticAdam");
  adam<ens::Nadam>(m, "Nadam");
  adam<ens::NadaMax>(m, "NadaMax");
  adam<ens::AdaBelief>(m, "AdaBelief", 1e-12);
  adam<ens::FTML>(m, "FTML");
  adam<ens::SWATS>(m, "SWATS");
  adam<ens::Yogi>(m, "Yogi");
  bounded<ens::AdaBound>(m, "AdaBound");
  bounded<ens::AMSBound>(m, "AMSBound");

  stochastic<ens::Padam>(m, "Padam", "Partially adaptive momentum estimation.")
      .def(py::init<double, size_t, double, double, double, double,
                    size_t, double, bool, bool, bool>(),
           arg("stepSize") = 0.001, arg("batchSize") = 32, arg("beta1") = 0.9,
           arg("beta2") = 0.999, arg("partial") = 0.25, arg("eps") = 1e-8,
           arg("maxIterations") = 100000, arg("tolerance") = 1e-5,
           arg("shuffle") = true, arg("resetPolicy") = true, arg("exactObjective") = false);

  stochastic<ens::QHAdam>(m, "QHAdam", "Quasi-hyperbolic Adam.")
      .def(py::init<double, size_t, double, double, double, double, double,
                    size_t, double, bool, bool, bool>(),
           arg("stepSize") = 0.001, arg("batchSize") = 32, arg("v1") = 0.7,
           arg("v2") = 1.0, arg("beta1") = 0.9, arg("beta2") = 0.999,
           arg("eps") = 1e-8, arg("maxIterations") = 100000,
           arg("tolerance") = 1e-5, arg("shuffle") = true,
           arg("resetPolicy") = true, arg("exactObjective") = false);
}
