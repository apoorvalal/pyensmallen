#include "first_order.hpp"

using py::arg;

template<typename T>
void varianceReduced(py::module_& m, const char* name)
{
  batched<T>(m, name, "Variance-reduced first-order optimizer for finite sums.")
      .def(py::init<double, size_t, size_t, size_t, double, bool>(),
           arg("stepSize") = 0.01, arg("batchSize") = 32, arg("maxIterations") = 1000,
           arg("innerIterations") = 0, arg("tolerance") = 1e-5, arg("shuffle") = true);
}

template<typename T>
void demon(py::module_& m, const char* name)
{
  stochastic<T>(m, name, "Adaptive gradient descent with decaying momentum.")
      .def(py::init<double, size_t, double, double, double, double,
                    size_t, double, bool, bool, bool>(),
           arg("stepSize") = 0.001, arg("batchSize") = 32, arg("momentum") = 0.9,
           arg("beta1") = 0.9, arg("beta2") = 0.999, arg("eps") = 1e-8,
           arg("maxIterations") = 100000, arg("tolerance") = 1e-5,
           arg("shuffle") = true, arg("resetPolicy") = true, arg("exactObjective") = false);
}

template<typename T>
void katyusha(py::module_& m, const char* name)
{
  batchInterface<T>(m, name, "Accelerated finite-sum optimization.")
      .def(py::init<double, double, size_t, size_t, size_t, double, bool>(),
           arg("convexity") = 1.0, arg("lipschitz") = 10.0, arg("batchSize") = 32,
           arg("maxIterations") = 1000, arg("innerIterations") = 0,
           arg("tolerance") = 1e-5, arg("shuffle") = true);
}

void bindAdvanced(py::module_& m)
{
  katyusha<ens::Katyusha>(m, "Katyusha");
  katyusha<ens::KatyushaProximal>(m, "KatyushaProximal");
  varianceReduced<ens::SVRG>(m, "SVRG");
  varianceReduced<ens::SVRG_BB>(m, "SVRG_BB");
  varianceReduced<ens::SARAH>(m, "SARAH");
  varianceReduced<ens::SARAH_Plus>(m, "SARAH_Plus");
  batched<ens::IQN>(m, "IQN", "Incremental quasi-Newton optimization.")
      .def(py::init<double, size_t, size_t, double>(), arg("stepSize") = 0.01,
           arg("batchSize") = 10, arg("maxIterations") = 100000, arg("tolerance") = 1e-5);

  demon<ens::DemonAdam>(m, "DemonAdam");
  demon<ens::DemonAdaMax>(m, "DemonAdaMax");
  demon<ens::DemonAMSGrad>(m, "DemonAMSGrad");
  demon<ens::DemonNadam>(m, "DemonNadam");
  demon<ens::DemonNadaMax>(m, "DemonNadaMax");
  demon<ens::DemonOptimisticAdam>(m, "DemonOptimisticAdam");
  stochastic<ens::DemonSGD>(m, "DemonSGD", "SGD with decaying momentum.")
      .def(py::init<double, size_t, double, size_t, double, bool, bool, bool>(),
           arg("stepSize") = 0.001, arg("batchSize") = 32, arg("momentum") = 0.9,
           arg("maxIterations") = 100000, arg("tolerance") = 1e-5,
           arg("shuffle") = true, arg("resetPolicy") = true, arg("exactObjective") = false);

  batched<ens::Eve>(m, "Eve", "Adaptive optimization with objective feedback.")
      .def(py::init<double, size_t, double, double, double, double,
                    double, size_t, double, bool, bool>(),
           arg("stepSize") = 0.001, arg("batchSize") = 32, arg("beta1") = 0.9,
           arg("beta2") = 0.999, arg("beta3") = 0.999, arg("eps") = 1e-8,
           arg("clip") = 10.0, arg("maxIterations") = 100000,
           arg("tolerance") = 1e-5, arg("shuffle") = true, arg("exactObjective") = false);
  stochastic<ens::SGDR<>>(m, "SGDR", "SGD with warm restarts.")
      .def(py::init<size_t, double, size_t, double, size_t, double, bool>(),
           arg("epochRestart") = 50, arg("multFactor") = 2.0, arg("batchSize") = 1000,
           arg("stepSize") = 0.01, arg("maxIterations") = 100000,
           arg("tolerance") = 1e-5, arg("shuffle") = true);
  stochastic<ens::SnapshotSGDR<>>(m, "SnapshotSGDR", "Snapshot ensemble SGD.")
      .def(py::init<size_t, double, size_t, double, size_t, double, bool, size_t, bool>(),
           arg("epochRestart") = 50, arg("multFactor") = 2.0, arg("batchSize") = 1000,
           arg("stepSize") = 0.01, arg("maxIterations") = 100000, arg("tolerance") = 1e-5,
           arg("shuffle") = true, arg("snapshots") = 5, arg("accumulate") = true);
  stochastic<ens::SPALeRASGD<>>(m, "SPALeRASGD", "SGD with adaptive learning rates.")
      .def(py::init<double, size_t, size_t, double, double, double, double, double, bool>(),
           arg("stepSize") = 0.01, arg("batchSize") = 32, arg("maxIterations") = 100000,
           arg("tolerance") = 1e-5, arg("lambda_") = 0.01, arg("alpha") = 0.001,
           arg("eps") = 1e-6, arg("adaptRate") = 3.10e-8, arg("shuffle") = true);
  batched<ens::BigBatchSGD<>>(m, "BigBatchSGD", "SGD with adaptive batch sizes.")
      .def(py::init<size_t, double, double, size_t, double, bool, bool>(),
           arg("batchSize") = 1000, arg("stepSize") = 0.01, arg("batchDelta") = 0.1,
           arg("maxIterations") = 100000, arg("tolerance") = 1e-5,
           arg("shuffle") = true, arg("exactObjective") = false);
  descent<ens::Lookahead<>>(m, "Lookahead", "Lookahead with Adam as the inner optimizer.")
      .def(py::init<double, size_t, size_t, double>(), arg("stepSize") = 0.5,
           arg("k") = 5, arg("maxIterations") = 100000, arg("tolerance") = 1e-5);
}
