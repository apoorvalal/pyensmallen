#pragma once

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <ensmallen.hpp>
#include <algorithm>
#include <numeric>
#include <random>

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using DifferentiableFunction = std::function<double(py::array_t<double>, py::array_t<double>)>;
using BatchFunction = std::function<double(py::array_t<double>, py::array_t<double>,
                                           py::array_t<size_t>)>;

inline arma::vec copyVector(const Array& x)
{
  if (x.ndim() != 1 || x.size() == 0)
    throw py::value_error("expected a nonempty 1D vector");
  arma::vec v(x.data(), x.size());
  if (!v.is_finite())
    throw py::value_error("expected finite vector entries");
  return v;
}

// The standard objective is a single term. For a separable objective ensmallen
// owns the iteration schedule and this wrapper owns the permutation of rows.
class DifferentiableFunctionWrapper
{
 public:
  explicit DifferentiableFunctionWrapper(DifferentiableFunction f)
      : full(std::move(f)) {}

  DifferentiableFunctionWrapper(BatchFunction f, size_t count, uint32_t seed)
      : batch(std::move(f)), order(count), rng(seed)
  {
    if (!count) throw py::value_error("n_samples must be positive");
    std::iota(order.begin(), order.end(), size_t(0));
  }

  size_t NumFunctions() const { return batch ? order.size() : 1; }
  void Shuffle() { std::shuffle(order.begin(), order.end(), rng); }

  double Evaluate(const arma::mat& x) { return Evaluate(x, 0, NumFunctions()); }
  void Gradient(const arma::mat& x, arma::mat& g)
  {
    EvaluateWithGradient(x, g);
  }
  double EvaluateWithGradient(const arma::mat& x, arma::mat& g)
  {
    return EvaluateWithGradient(x, 0, g, NumFunctions());
  }
  double Evaluate(const arma::mat& x, size_t begin, size_t count)
  {
    return call(x, begin, count, nullptr);
  }
  void Gradient(const arma::mat& x, size_t begin, arma::mat& g, size_t count)
  {
    EvaluateWithGradient(x, begin, g, count);
  }
  double EvaluateWithGradient(const arma::mat& x, size_t begin, arma::mat& g,
                              size_t count)
  {
    return call(x, begin, count, &g);
  }

 private:
  double call(const arma::mat& x, size_t begin, size_t count, arma::mat* g)
  {
    py::array_t<double> params(x.n_elem, x.memptr()), grad(x.n_elem);
    std::fill_n(grad.mutable_data(), x.n_elem, 0.0);
    double loss;
    if (batch)
    {
      if (begin >= order.size() || count > order.size() - begin)
        throw py::value_error("invalid batch range");
      loss = batch(params, grad, py::array_t<size_t>(count, order.data() + begin));
    }
    else
      loss = full(params, grad);

    if (g)
    {
      if (grad.ndim() != 1 || size_t(grad.size()) != x.n_elem ||
          !py::array_t<double>::check_(grad) || !(grad.flags() & py::array::c_style))
        throw py::value_error("objective must write the gradient in place");
      *g = arma::mat(grad.data(), x.n_rows, x.n_cols);
    }
    return loss;
  }

  DifferentiableFunction full;
  BatchFunction batch;
  std::vector<size_t> order;
  std::mt19937 rng;
};

template<typename Optimizer, typename Objective>
py::array_t<double> optimizeVector(Optimizer& optimizer, Objective& objective,
                                   const Array& initial)
{
  arma::mat result = copyVector(initial);
  // IQN forms u.t() - vectorise(g) internally and needs row coordinates.
  if constexpr (std::is_same_v<Optimizer, ens::IQN>)
    result = result.t();
  optimizer.Optimize(objective, result);
  return py::array_t<double>(result.n_elem, result.memptr());
}

template<typename T, typename = void>
struct HasBatchSize : std::false_type {};

template<typename T>
struct HasBatchSize<T, std::void_t<decltype(std::declval<T&>().BatchSize())>>
    : std::true_type {};

template<typename Optimizer>
py::array_t<double> minimize(Optimizer& optimizer, DifferentiableFunction fn,
                            const Array& initial)
{
  if constexpr (HasBatchSize<Optimizer>::value)
    if (!optimizer.BatchSize()) throw py::value_error("batchSize must be positive");
  DifferentiableFunctionWrapper objective(std::move(fn));
  return optimizeVector(optimizer, objective, initial);
}
