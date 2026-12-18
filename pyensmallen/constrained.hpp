#pragma once

#include "utils.hpp"

// First, define the simplex solver in the ens namespace
namespace ens
{
  class ConstrSimplexSolver
  {
  public:
    ConstrSimplexSolver() {}

    template <typename MatType>
    void Optimize(const MatType &v, MatType &s)
    {
      s.zeros(v.n_elem);
      s(v.index_min()) = 1.0;
    }
  };
} // namespace ens

// Wrapper for FrankWolfe optimizer with L_p ball constraints
class PyFrankWolfe
{
public:
  PyFrankWolfe(double p = 2.0,
               size_t maxIterations = 100000,
               double tolerance = 1e-10)
      : optimizer(
            ens::ConstrLpBallSolver(p),
            ens::UpdateClassic(),
            maxIterations,
            tolerance)
  {
    if (!(p >= 1.0)) throw py::value_error("p must be at least 1");
  }

  // Constructor with explicit lambda
  PyFrankWolfe(double p,
               const Array& lambda,
               size_t maxIterations = 100000,
               double tolerance = 1e-10)
      : optimizer(
            ens::ConstrLpBallSolver(p,
                                    copyVector(lambda)),
            ens::UpdateClassic(),
            maxIterations,
            tolerance), weights(lambda.size())
  {
    if (!(p >= 1.0)) throw py::value_error("p must be at least 1");
    if (std::any_of(lambda.data(), lambda.data() + weights, [](double v) { return v <= 0; }))
      throw py::value_error("constraint weights must be positive");
  }

  size_t getMaxIterations() const { return optimizer.MaxIterations(); }
  void setMaxIterations(size_t maxIterations)
  {
    optimizer.MaxIterations() = maxIterations;
  }

  double getTolerance() const { return optimizer.Tolerance(); }
  void setTolerance(double tolerance) { optimizer.Tolerance() = tolerance; }

  py::array_t<double> Optimize(DifferentiableFunction f, const Array& initial)
  {
    if (weights && weights != size_t(initial.size()))
      throw py::value_error("expected one constraint weight per parameter");
    return minimize(optimizer, std::move(f), initial);
  }

private:
  ens::FrankWolfe<ens::ConstrLpBallSolver, ens::UpdateClassic> optimizer;
  size_t weights = 0;
};

// Wrapper for FrankWolfe optimizer with simplex constraints
class PySimplexFrankWolfe
{
public:
  PySimplexFrankWolfe(size_t maxIterations = 100000,
                      double tolerance = 1e-10)
      : optimizer(
            ens::ConstrSimplexSolver(),
            ens::UpdateClassic(),
            maxIterations,
            tolerance) {}

  size_t getMaxIterations() const { return optimizer.MaxIterations(); }
  void setMaxIterations(size_t maxIterations)
  {
    optimizer.MaxIterations() = maxIterations;
  }

  double getTolerance() const { return optimizer.Tolerance(); }
  void setTolerance(double tolerance) { optimizer.Tolerance() = tolerance; }

  py::array_t<double> Optimize(DifferentiableFunction f, const Array& initial)
  {
    return minimize(optimizer, std::move(f), initial);
  }

private:
  ens::FrankWolfe<ens::ConstrSimplexSolver, ens::UpdateClassic> optimizer;
};
