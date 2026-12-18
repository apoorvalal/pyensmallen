#pragma once

#include "utils.hpp"

// Preserve the established camelCase API and native defaults.
template<typename T>
py::class_<T> smooth(py::module_& m, const char* name, const char* doc)
{
  py::class_<T> cls(m, name, doc);
  cls.def("optimize", &minimize<T>, py::arg("objective"), py::arg("initial_point"),
          "Minimize objective(params, gradient) from a copy of initial_point.")
     .def_property("maxIterations", [](T& t) { return t.MaxIterations(); },
                   [](T& t, size_t n) { t.MaxIterations() = n; })
     .def_property("tolerance", [](T& t) { return t.Tolerance(); },
                   [](T& t, double v) { t.Tolerance() = v; });
  return cls;
}

template<typename T>
py::class_<T> descent(py::module_& m, const char* name, const char* doc)
{
  auto cls = smooth<T>(m, name, doc);
  cls.def_property("stepSize", [](T& t) { return t.StepSize(); },
                   [](T& t, double v) { t.StepSize() = v; });
  return cls;
}

template<typename T>
py::class_<T> batchInterface(py::module_& m, const char* name, const char* doc)
{
  auto cls = smooth<T>(m, name, doc);
  cls.def_property("batchSize", [](T& t) { return t.BatchSize(); },
                   [](T& t, size_t v) {
                     if (v == 0) throw py::value_error("batchSize must be positive");
                     t.BatchSize() = v;
                   })
     .def("optimize_batches", [](T& t, BatchFunction fn, const Array& initial,
                                 size_t n, uint32_t seed) {
          if (!t.BatchSize()) throw py::value_error("batchSize must be positive");
          DifferentiableFunctionWrapper objective(std::move(fn), n, seed);
          return optimizeVector(t, objective, initial);
        }, py::arg("objective"), py::arg("initial_point"), py::arg("n_samples"),
           py::arg("seed") = 0,
           "Minimize objective(params, gradient, indices) using batches of rows.");
  return cls;
}

template<typename T>
py::class_<T> batched(py::module_& m, const char* name, const char* doc)
{
  auto cls = batchInterface<T>(m, name, doc);
  cls.def_property("stepSize", [](T& t) { return t.StepSize(); },
                   [](T& t, double v) { t.StepSize() = v; });
  return cls;
}

template<typename T>
py::class_<T> stochastic(py::module_& m, const char* name, const char* doc)
{
  auto cls = batched<T>(m, name, doc);
  cls.def_property("shuffle", [](T& t) { return t.Shuffle(); },
                   [](T& t, bool v) { t.Shuffle() = v; })
     .def_property("resetPolicy", [](T& t) { return t.ResetPolicy(); },
                   [](T& t, bool v) { t.ResetPolicy() = v; })
     .def_property("exactObjective", [](T& t) { return t.ExactObjective(); },
                   [](T& t, bool v) { t.ExactObjective() = v; });
  return cls;
}
