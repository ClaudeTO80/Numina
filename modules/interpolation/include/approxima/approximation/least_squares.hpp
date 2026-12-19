/**
 * @file least_squares.hpp
 * @brief Polynomial least-squares approximation of sample sets.
 *
 * An approximant does not pass through the samples. It minimises the sum of squared
 * residuals sum_i (y_i - p(x_i))^2 over polynomials p of a given degree.
 *
 * Chebyshev basis on the scaled domain, and Householder QR. See common.hpp.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <vector>
#include "common.hpp"
#include "../core/policies.hpp"
#include "../core/result.hpp"
#include "../data/sample_set.hpp"

namespace numina::approxima {

/**
 * @brief Polynomial of fixed degree fitted to a sample set by least squares.
 * @tparam X Coordinate type (arithmetic).
 * @tparam Y Ordinate type (floating point).
 */
template<Coordinate X, std::floating_point Y>
class LeastSquaresPolynomial {
public:
    /**
     * @brief Fits a polynomial of degree @p degree to @p data.
     *
     * Needs at least degree + 1 samples. Each sample has equal weight.
     *
     * @return The fitted polynomial, invalid_input when there are too few samples,
     *         singular_system when the basis is numerically rank-deficient, or
     *         numerical_instability when the fit is not finite.
     */
    static Result<LeastSquaresPolynomial> fit(const SampleSet<X, Y>& data,
                                              std::size_t degree,
                                              EvaluationOptions options = {}) {
        const auto& s = data.samples();
        const std::size_t m = s.size();
        const std::size_t p = degree + 1;
        if (m < p)
            return std::unexpected(Error{ErrorCode::invalid_input,
                "Least-squares fit needs at least degree + 1 samples"});

        const auto domain = make_domain(data);
        if (!domain) return std::unexpected(domain.error());

        std::vector<double> a(m * p);
        std::vector<double> b(m);
        for (std::size_t i = 0; i < m; ++i) {
            detail::chebyshev_row(domain->to_t(static_cast<double>(s[i].x)), p, &a[i * p]);
            b[i] = static_cast<double>(s[i].y);
        }
        auto coefficients = detail::solve_least_squares(std::move(a), std::move(b), m, p);
        if (!coefficients) return std::unexpected(coefficients.error());
        return LeastSquaresPolynomial(std::move(*coefficients), *domain, options, data);
    }

    /** @brief Value at @p q under the extrapolation policy. */
    Result<Y> evaluate(X q) const {
        auto plan = detail::plan_query(static_cast<double>(q), domain_, options_.extrapolation);
        if (!plan) return std::unexpected(plan.error());
        const double value = detail::clenshaw(coefficients_.data(), coefficients_.size(), plan->t);
        if (!std::isfinite(value))
            return std::unexpected(Error{ErrorCode::numerical_instability, "Least-squares evaluation is not finite"});
        return static_cast<Y>(value);
    }

    /** @brief First derivative at @p q. Zero where the query was clamped. */
    Result<Y> derivative(X q) const {
        auto plan = detail::plan_query(static_cast<double>(q), domain_, options_.extrapolation);
        if (!plan) return std::unexpected(plan.error());
        if (plan->constant) return static_cast<Y>(0.0);
        const double value = detail::clenshaw_derivative(coefficients_.data(), coefficients_.size(), plan->t)
                           / domain_.half_width;
        if (!std::isfinite(value))
            return std::unexpected(Error{ErrorCode::numerical_instability, "Least-squares derivative is not finite"});
        return static_cast<Y>(value);
    }

    /** @brief Polynomial degree. */
    std::size_t degree() const noexcept { return coefficients_.size() - 1; }
    /** @brief Chebyshev coefficients c_0..c_k in the scaled variable t. */
    const std::vector<double>& coefficients() const noexcept { return coefficients_; }
    /** @brief Largest absolute residual |y_i - p(x_i)| over the fitted samples. */
    double max_residual() const noexcept { return max_residual_; }
    /** @brief Root-mean-square residual over the fitted samples. */
    double rms_residual() const noexcept { return rms_residual_; }
    /** @brief Lower bound of the fitted domain. */
    double domain_min() const noexcept { return domain_.lower(); }
    /** @brief Upper bound of the fitted domain. */
    double domain_max() const noexcept { return domain_.upper(); }

private:
    /// @brief Builds the scaled domain of the samples, rejecting a degenerate or non-finite width.
    static Result<detail::ScaledDomain> make_domain(const SampleSet<X, Y>& data) {
        const auto& s = data.samples();
        const double lo = static_cast<double>(s.front().x);
        const double hi = static_cast<double>(s.back().x);
        const double half = 0.5 * (hi - lo);
        if (!(half > 0.0) || !std::isfinite(half))
            return std::unexpected(Error{ErrorCode::invalid_input, "Sample domain must have finite positive width"});
        return detail::ScaledDomain{0.5 * (lo + hi), half};
    }

    /// @brief Stores the fitted coefficients and the scaled domain, and computes the residuals from the model.
    LeastSquaresPolynomial(std::vector<double> coefficients, detail::ScaledDomain domain,
                           EvaluationOptions options, const SampleSet<X, Y>& data)
        : coefficients_(std::move(coefficients)), domain_(domain), options_(options) {
        // Residuals come from the model itself, not from the QR factors.
        double sum_squares = 0.0;
        for (const auto& sample : data.samples()) {
            const double r = static_cast<double>(sample.y)
                - detail::clenshaw(coefficients_.data(), coefficients_.size(),
                                   domain_.to_t(static_cast<double>(sample.x)));
            max_residual_ = std::max(max_residual_, std::fabs(r));
            sum_squares += r * r;
        }
        rms_residual_ = std::sqrt(sum_squares / static_cast<double>(data.size()));
    }

    std::vector<double> coefficients_;   ///< Chebyshev coefficients in t.
    detail::ScaledDomain domain_{};      ///< Map from x to t.
    EvaluationOptions options_{};        ///< Extrapolation policy.
    double max_residual_{0.0};           ///< Largest absolute residual.
    double rms_residual_{0.0};           ///< Root-mean-square residual.
};

} // namespace numina::approxima
