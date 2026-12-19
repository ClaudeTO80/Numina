/**
 * @file quadpack.hpp
 * @brief QUADPACK backend for 1D quadrature (optional, needs NUMINA_QUADPACK).
 *
 * Wraps QUADPACK (https://github.com/jacobwilliams/quadpack, BSD-3-Clause) through
 * the C layer in src/quadpack/. The functions here have the same signatures and
 * error contract as numina::quadrature::native, so the public dispatch in
 * numina/quadrature/dispatch.hpp can choose either.
 *
 * Differences from the native driver, all documented in the README:
 *  - QUADPACK's 21-point rule (finite) and 15-point transformed rule (infinite)
 *    are fixed; Options carries no key.
 *  - With abs_tol == 0, QUADPACK requires rel_tol >= 50 * epsilon, and this
 *    wrapper returns Error::invalid_tolerance for smaller values instead of
 *    silently changing them.
 *  - Exceptions thrown by the integrand are not swallowed: the first one is
 *    rethrown to the caller after QUADPACK has returned, so no Fortran frame is
 *    unwound. Non-finite values produce Error::non_finite_integrand.
 *  - QUADPACK prints a diagnostic on stderr when it returns abnormally.
 */
#ifndef NUMINA_BACKEND_QUADPACK_HPP
#define NUMINA_BACKEND_QUADPACK_HPP

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <exception>
#include <expected>
#include <limits>
#include <type_traits>
#include <utility>

#include "numina/error.hpp"
#include "numina/quadrature/adaptive.hpp"

extern "C" {
/// Callback type of the C layer: value of the integrand at x.
typedef double (*numina_qp_fn)(double x, void* data);

int numina_qags(numina_qp_fn fn, void* data, double a, double b, double epsabs, double epsrel,
                int limit, double* result, double* abserr, int* neval, int* last);
int numina_qagi(numina_qp_fn fn, void* data, double bound, int inf, double epsabs, double epsrel,
                int limit, double* result, double* abserr, int* neval, int* last);
}

namespace numina::quadrature::quadpack {

namespace detail {

/// State shared between the C++ caller and the trampoline during one call.
template <typename G>
struct Box {
    G* integrand;
    std::exception_ptr error;   ///< first exception thrown by the integrand
    bool non_finite = false;    ///< a non-finite value was returned at some point
};

/// Trampoline with the C signature: evaluates the integrand, records failures.
template <typename G>
double trampoline(double x, void* p) {
    auto* box = static_cast<Box<G>*>(p);
    if (box->error || box->non_finite) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    try {
        const double fx = static_cast<double>((*box->integrand)(x));
        if (!std::isfinite(fx)) {
            box->non_finite = true;
            return std::numeric_limits<double>::quiet_NaN();
        }
        return fx;
    } catch (...) {
        box->error = std::current_exception();
        return std::numeric_limits<double>::quiet_NaN();
    }
}

/// Maps QUADPACK's ier (ier != 0) to Numina's error codes.
[[nodiscard]] inline Error map_ier(int ier, bool tolerance_related) noexcept {
    switch (ier) {
        case 1: return Error::max_subdivisions_reached;
        case 2: return Error::roundoff_detected;
        case 3: return Error::ill_behaved_integrand;
        case 4: return Error::roundoff_detected;
        case 5: return Error::integral_divergent;
        case -1: return Error::allocation_failed;
        case 6: return tolerance_related ? Error::invalid_tolerance : Error::invalid_option;
        default: return Error::invalid_option;
    }
}

/// True when QUADPACK would reject the absolute/relative tolerance pair.
[[nodiscard]] inline bool quadpack_rejects_tolerance(const Options& opt) noexcept {
    const double floor_rel = std::max(50.0 * std::numeric_limits<double>::epsilon(), 0.5e-28);
    return opt.abs_tol <= 0.0 && opt.rel_tol < floor_rel;
}

/// Shared validation, same contract as the native driver.
[[nodiscard]] inline std::expected<void, Error> validate(const Options& opt) noexcept {
    if (!(opt.abs_tol >= 0.0) || !(opt.rel_tol >= 0.0) ||
        !(std::max(opt.abs_tol, opt.rel_tol) > 0.0)) {
        return std::unexpected(Error::invalid_tolerance);
    }
    if (opt.max_subdivisions == 0 ||
        opt.max_subdivisions > static_cast<std::size_t>(std::numeric_limits<int>::max() / 4)) {
        return std::unexpected(Error::invalid_option);
    }
    if (quadpack_rejects_tolerance(opt)) {
        return std::unexpected(Error::invalid_tolerance);
    }
    return {};
}

/// Converts the C-layer outcome into the public result, rethrowing integrand exceptions.
template <typename G>
[[nodiscard]] std::expected<Result, Error> finish(const Box<G>& box, int ier, double value,
                                                  double abserr, int neval, int last,
                                                  bool tolerance_related) {
    if (box.error) {
        std::rethrow_exception(box.error);
    }
    if (box.non_finite) {
        return std::unexpected(Error::non_finite_integrand);
    }
    if (ier != 0) {
        return std::unexpected(map_ier(ier, tolerance_related));
    }
    return Result{value, abserr, static_cast<std::size_t>(neval),
                  static_cast<std::size_t>(last), Backend::quadpack};
}

} // namespace detail

/**
 * @brief Integrates f over [a, b] with QUADPACK (21-point Kronrod, dqags).
 *
 * Same contract as numina::quadrature::native::integrate(). A reversed interval
 * gives the negated integral; a == b gives zero with no evaluations.
 */
template <typename F>
    requires std::convertible_to<std::invoke_result_t<F&, double>, double>
[[nodiscard]] std::expected<Result, Error> integrate(F&& f, double a, double b,
                                                     Options opt = {}) {
    if (!std::isfinite(a) || !std::isfinite(b)) {
        return std::unexpected(Error::invalid_interval);
    }
    if (auto ok = detail::validate(opt); !ok) {
        return std::unexpected(ok.error());
    }
    if (a == b) {
        return Result{0.0, 0.0, 0, 0, Backend::quadpack};
    }
    using G = std::remove_reference_t<F>;
    detail::Box<G> box{&f, nullptr, false};
    double value = 0.0;
    double abserr = 0.0;
    int neval = 0;
    int last = 0;
    const int ier = numina_qags(&detail::trampoline<G>, &box, a, b, 0.0, opt.rel_tol,
                                static_cast<int>(opt.max_subdivisions), &value, &abserr,
                                &neval, &last);
    return detail::finish(box, ier, value, abserr, neval, last, true);
}

/** @brief Integrates f over [a, +inf) (QUADPACK dqagi, inf = 1). */
template <typename F>
    requires std::convertible_to<std::invoke_result_t<F&, double>, double>
[[nodiscard]] std::expected<Result, Error> integrate_to_infinity(F&& f, double a,
                                                                 Options opt = {}) {
    if (!std::isfinite(a)) {
        return std::unexpected(Error::invalid_interval);
    }
    if (auto ok = detail::validate(opt); !ok) {
        return std::unexpected(ok.error());
    }
    using G = std::remove_reference_t<F>;
    detail::Box<G> box{&f, nullptr, false};
    double value = 0.0;
    double abserr = 0.0;
    int neval = 0;
    int last = 0;
    const int ier = numina_qagi(&detail::trampoline<G>, &box, a, 1, 0.0, opt.rel_tol,
                                static_cast<int>(opt.max_subdivisions), &value, &abserr,
                                &neval, &last);
    return detail::finish(box, ier, value, abserr, neval, last, true);
}

/** @brief Integrates f over (-inf, b] (QUADPACK dqagi, inf = -1). */
template <typename F>
    requires std::convertible_to<std::invoke_result_t<F&, double>, double>
[[nodiscard]] std::expected<Result, Error> integrate_from_infinity(F&& f, double b,
                                                                   Options opt = {}) {
    if (!std::isfinite(b)) {
        return std::unexpected(Error::invalid_interval);
    }
    if (auto ok = detail::validate(opt); !ok) {
        return std::unexpected(ok.error());
    }
    using G = std::remove_reference_t<F>;
    detail::Box<G> box{&f, nullptr, false};
    double value = 0.0;
    double abserr = 0.0;
    int neval = 0;
    int last = 0;
    const int ier = numina_qagi(&detail::trampoline<G>, &box, b, -1, 0.0, opt.rel_tol,
                                static_cast<int>(opt.max_subdivisions), &value, &abserr,
                                &neval, &last);
    return detail::finish(box, ier, value, abserr, neval, last, true);
}

/** @brief Integrates f over (-inf, +inf) (QUADPACK dqagi, inf = 2). */
template <typename F>
    requires std::convertible_to<std::invoke_result_t<F&, double>, double>
[[nodiscard]] std::expected<Result, Error> integrate_whole_line(F&& f, Options opt = {}) {
    if (auto ok = detail::validate(opt); !ok) {
        return std::unexpected(ok.error());
    }
    using G = std::remove_reference_t<F>;
    detail::Box<G> box{&f, nullptr, false};
    double value = 0.0;
    double abserr = 0.0;
    int neval = 0;
    int last = 0;
    const int ier = numina_qagi(&detail::trampoline<G>, &box, 0.0, 2, 0.0, opt.rel_tol,
                                static_cast<int>(opt.max_subdivisions), &value, &abserr,
                                &neval, &last);
    return detail::finish(box, ier, value, abserr, neval, last, true);
}

} // namespace numina::quadrature::quadpack

#endif // NUMINA_BACKEND_QUADPACK_HPP
