/**
 * @file batch.hpp
 * @brief Evaluation of one interpolator at many query points.
 *
 * With OpenMP enabled (the compiler defines _OPENMP), the loop runs in parallel.
 * The loop uses a signed int index and a single `parallel for` directive, which
 * is the subset of OpenMP 2.0 that MSVC /openmp supports.
 */
#pragma once
#include "core/result.hpp"

#include <cassert>
#include <cstddef>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace numina::approxima {

/**
 * @brief Evaluates @p model at every query point.
 *
 * @tparam Model Any type with `Result<Y> evaluate(X) const` that is safe to call concurrently
 *         (all Approxima interpolators are).
 * @tparam X Query coordinate type.
 * @param model Interpolator to evaluate.
 * @param queries Query coordinates. At most INT_MAX elements.
 * @return One result per query, in the same order.
 */
template<class Model, class X>
[[nodiscard]] auto evaluate_all(const Model& model, std::span<const X> queries) {
    using Value_result = decltype(model.evaluate(std::declval<X>()));

    const std::size_t count = queries.size();
    assert(count <= static_cast<std::size_t>(std::numeric_limits<int>::max()));
    // The placeholder is needed because the element type is not default-constructible in
    // general. Every slot is overwritten below.
    std::vector<Value_result> results(
        count, Value_result(std::unexpected(Error{ErrorCode::invalid_input, "not evaluated"})));

    const int signed_count = static_cast<int>(count);
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int i = 0; i < signed_count; ++i)
        results[static_cast<std::size_t>(i)] = model.evaluate(queries[static_cast<std::size_t>(i)]);
    return results;
}

} // namespace numina::approxima
