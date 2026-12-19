/**
 * @file dispatch.hpp
 * @brief Public 1D quadrature API: chooses QUADPACK when it is linked.
 *
 * With NUMINA_HAS_QUADPACK (set by CMake when NUMINA_QUADPACK=ON), the functions
 * below use the QUADPACK backend. Otherwise they use the native driver. Both
 * return std::expected<Result, Error>, and Result::backend says which one ran.
 * The native implementation stays reachable as numina::quadrature::native.
 *
 * tanh_sinh() is not dispatched: QUADPACK has no tanh-sinh rule, so it remains
 * the native method for integrable endpoint singularities.
 */
#ifndef NUMINA_QUADRATURE_DISPATCH_HPP
#define NUMINA_QUADRATURE_DISPATCH_HPP

#include <concepts>
#include <type_traits>
#include <utility>

#include "numina/quadrature/adaptive.hpp"

#if defined(NUMINA_HAS_QUADPACK) && NUMINA_HAS_QUADPACK
#include "numina/backend/quadpack.hpp"
#endif

namespace numina::quadrature {

#if defined(NUMINA_HAS_QUADPACK) && NUMINA_HAS_QUADPACK
/// Backend used by the public functions in this build.
inline constexpr Backend default_backend = Backend::quadpack;
namespace impl = quadpack;
#else
/// Backend used by the public functions in this build.
inline constexpr Backend default_backend = Backend::native;
namespace impl = native;
#endif

/** @brief Integrates f over [a, b] with the default backend. See native::integrate(). */
template <typename F>
    requires std::convertible_to<std::invoke_result_t<F&, double>, double>
[[nodiscard]] std::expected<Result, Error> integrate(F&& f, double a, double b,
                                                     Options opt = {}) {
    return impl::integrate(std::forward<F>(f), a, b, opt);
}

/** @brief Integrates f over [a, +inf) with the default backend. */
template <typename F>
    requires std::convertible_to<std::invoke_result_t<F&, double>, double>
[[nodiscard]] std::expected<Result, Error> integrate_to_infinity(F&& f, double a,
                                                                 Options opt = {}) {
    return impl::integrate_to_infinity(std::forward<F>(f), a, opt);
}

/** @brief Integrates f over (-inf, b] with the default backend. */
template <typename F>
    requires std::convertible_to<std::invoke_result_t<F&, double>, double>
[[nodiscard]] std::expected<Result, Error> integrate_from_infinity(F&& f, double b,
                                                                   Options opt = {}) {
    return impl::integrate_from_infinity(std::forward<F>(f), b, opt);
}

/** @brief Integrates f over (-inf, +inf) with the default backend. */
template <typename F>
    requires std::convertible_to<std::invoke_result_t<F&, double>, double>
[[nodiscard]] std::expected<Result, Error> integrate_whole_line(F&& f, Options opt = {}) {
    return impl::integrate_whole_line(std::forward<F>(f), opt);
}

} // namespace numina::quadrature

#endif // NUMINA_QUADRATURE_DISPATCH_HPP
