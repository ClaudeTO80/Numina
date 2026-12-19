/**
 * @file minimax.hpp
 * @brief Discrete uniform (minimax) polynomial approximation by the Remez exchange algorithm.
 *
 * Minimises max_i |y_i - p(x_i)| over polynomials p of degree n, where the maximum runs
 * over the samples. The optimum is characterised by n + 2 reference points at which
 * the error alternates in sign with equal magnitude (equioscillation). The algorithm
 * moves the reference to the extrema of the current error until that holds.
 *
 * Guarantees and limits:
 * - The result is the discrete minimax over the given samples, not over the continuous
 *   interval. Denser samples approach the continuous minimax.
 * - The Chebyshev basis is a Haar system on distinct points, so the iteration is well
 *   posed. Convergence is checked, and the best iterate is kept if the iteration stops
 *   without meeting the tolerance (see converged()).
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <limits>
#include <vector>
#include "common.hpp"
#include "../core/policies.hpp"
#include "../core/result.hpp"
#include "../data/sample_set.hpp"

namespace numina::approxima {

/** @brief Iteration control for the Remez exchange. */
struct MinimaxControl {
    std::size_t max_iterations{100};        ///< Exchange steps before giving up.
    double relative_tolerance{1.0e-10};     ///< Stop when (max error - level) <= tol * max error.
};

/**
 * @brief Polynomial of fixed degree with minimal maximum error on a sample set.
 * @tparam X Coordinate type (arithmetic).
 * @tparam Y Ordinate type (floating point).
 */
template<Coordinate X, std::floating_point Y>
class MinimaxPolynomial {
public:
    /**
     * @brief Computes the discrete minimax polynomial of degree @p degree.
     *
     * Needs at least degree + 2 samples, so that a reference of n + 2 points exists.
     *
     * @return The fit, or invalid_input when there are too few samples, singular_system
     *         when a reference system is singular.
     */
    static Result<MinimaxPolynomial> fit(const SampleSet<X, Y>& data, std::size_t degree,
                                         EvaluationOptions options = {},
                                         MinimaxControl control = {}) {
        const auto& s = data.samples();
        const std::size_t m = s.size();
        const std::size_t p = degree + 1;      // number of basis functions
        const std::size_t r = degree + 2;      // reference size
        if (m < r)
            return std::unexpected(Error{ErrorCode::invalid_input,
                "Minimax fit needs at least degree + 2 samples"});

        const double lo = static_cast<double>(s.front().x);
        const double hi = static_cast<double>(s.back().x);
        const double half = 0.5 * (hi - lo);
        if (!(half > 0.0) || !std::isfinite(half))
            return std::unexpected(Error{ErrorCode::invalid_input, "Sample domain must have finite positive width"});
        const detail::ScaledDomain domain{0.5 * (lo + hi), half};

        // Basis values at every sample, and the ordinates.
        std::vector<double> basis(m * p);
        std::vector<double> y(m);
        for (std::size_t i = 0; i < m; ++i) {
            detail::chebyshev_row(domain.to_t(static_cast<double>(s[i].x)), p, &basis[i * p]);
            y[i] = static_cast<double>(s[i].y);
        }

        // Initial reference: indices spread evenly over the samples. Strictly increasing
        // because m - 1 >= r - 1.
        std::vector<std::size_t> reference(r);
        for (std::size_t k = 0; k < r; ++k) reference[k] = (k * (m - 1)) / (r - 1);

        std::vector<double> error(m);
        std::vector<double> best_coefficients;
        double best_max = std::numeric_limits<double>::infinity();
        double best_level = 0.0;
        bool converged = false;
        std::size_t iterations = 0;

        for (std::size_t iter = 0; iter < control.max_iterations; ++iter) {
            iterations = iter + 1;

            // Reference system: sum_j c_j T_j(t_k) + (-1)^k E = y_k at reference points.
            std::vector<double> a(r * r);
            std::vector<double> b(r);
            for (std::size_t k = 0; k < r; ++k) {
                const std::size_t i = reference[k];
                for (std::size_t j = 0; j < p; ++j) a[k * r + j] = basis[i * p + j];
                a[k * r + p] = (k % 2 == 0) ? 1.0 : -1.0;
                b[k] = y[i];
            }
            auto solution = detail::solve_square(std::move(a), std::move(b), r);
            if (!solution) return std::unexpected(solution.error());
            const std::vector<double>& x = *solution;
            const double level = x[p];

            // Error over all samples.
            double max_error = 0.0;
            for (std::size_t i = 0; i < m; ++i) {
                double model = 0.0;
                for (std::size_t j = 0; j < p; ++j) model += x[j] * basis[i * p + j];
                error[i] = y[i] - model;
                max_error = std::max(max_error, std::fabs(error[i]));
            }
            if (!std::isfinite(max_error))
                return std::unexpected(Error{ErrorCode::numerical_instability, "Minimax error is not finite"});

            if (max_error < best_max) {
                best_max = max_error;
                best_level = std::fabs(level);
                best_coefficients.assign(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(p));
            }
            if (max_error - std::fabs(level) <= control.relative_tolerance * max_error) {
                converged = true;
                break;
            }

            // Exchange: keep one extremum per run of equal-sign error, then drop extrema
            // from the ends until r remain. Dropping from the ends keeps alternation.
            std::vector<std::size_t> extrema;
            for (std::size_t i = 0; i < m;) {
                const bool positive = error[i] >= 0.0;
                std::size_t best = i;
                std::size_t j = i;
                while (j < m && (error[j] >= 0.0) == positive) {
                    if (std::fabs(error[j]) > std::fabs(error[best])) best = j;
                    ++j;
                }
                extrema.push_back(best);
                i = j;
            }
            if (extrema.size() < r) break;  // cannot exchange; not converged
            while (extrema.size() > r) {
                if (std::fabs(error[extrema.front()]) < std::fabs(error[extrema.back()]))
                    extrema.erase(extrema.begin());
                else
                    extrema.pop_back();
            }
            if (extrema == reference) break;  // stalled
            reference = std::move(extrema);
        }

        if (best_coefficients.empty())
            return std::unexpected(Error{ErrorCode::numerical_instability, "Remez iteration produced no result"});

        return MinimaxPolynomial(std::move(best_coefficients), domain, options, data,
                                 best_level, iterations, converged);
    }

    /** @brief Value at @p q under the extrapolation policy. */
    Result<Y> evaluate(X q) const {
        auto plan = detail::plan_query(static_cast<double>(q), domain_, options_.extrapolation);
        if (!plan) return std::unexpected(plan.error());
        const double value = detail::clenshaw(coefficients_.data(), coefficients_.size(), plan->t);
        if (!std::isfinite(value))
            return std::unexpected(Error{ErrorCode::numerical_instability, "Minimax evaluation is not finite"});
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
            return std::unexpected(Error{ErrorCode::numerical_instability, "Minimax derivative is not finite"});
        return static_cast<Y>(value);
    }

    /** @brief Polynomial degree. */
    std::size_t degree() const noexcept { return coefficients_.size() - 1; }
    /** @brief Chebyshev coefficients c_0..c_n in the scaled variable t. */
    const std::vector<double>& coefficients() const noexcept { return coefficients_; }
    /** @brief Largest absolute error over the samples; the quantity being minimised. */
    double max_error() const noexcept { return max_error_; }
    /** @brief Equioscillation level |E|. At convergence it equals max_error() up to the tolerance. */
    double level() const noexcept { return level_; }
    /** @brief Root-mean-square error over the samples. */
    double rms_error() const noexcept { return rms_error_; }
    /** @brief Exchange steps performed. */
    std::size_t iterations() const noexcept { return iterations_; }
    /** @brief True when the equioscillation tolerance was met. */
    bool converged() const noexcept { return converged_; }
    /** @brief Lower bound of the fitted domain. */
    double domain_min() const noexcept { return domain_.lower(); }
    /** @brief Upper bound of the fitted domain. */
    double domain_max() const noexcept { return domain_.upper(); }

private:
    /// @brief Stores the minimax coefficients, the scaled domain and the convergence information.
    MinimaxPolynomial(std::vector<double> coefficients, detail::ScaledDomain domain,
                      EvaluationOptions options, const SampleSet<X, Y>& data,
                      double level, std::size_t iterations, bool converged)
        : coefficients_(std::move(coefficients)), domain_(domain), options_(options),
          level_(level), iterations_(iterations), converged_(converged) {
        double sum_squares = 0.0;
        for (const auto& sample : data.samples()) {
            const double e = static_cast<double>(sample.y)
                - detail::clenshaw(coefficients_.data(), coefficients_.size(),
                                   domain_.to_t(static_cast<double>(sample.x)));
            max_error_ = std::max(max_error_, std::fabs(e));
            sum_squares += e * e;
        }
        rms_error_ = std::sqrt(sum_squares / static_cast<double>(data.size()));
    }

    std::vector<double> coefficients_;   ///< Chebyshev coefficients in t.
    detail::ScaledDomain domain_{};      ///< Map from x to t.
    EvaluationOptions options_{};        ///< Extrapolation policy.
    double level_{0.0};                  ///< Equioscillation level.
    std::size_t iterations_{0};          ///< Exchange steps performed.
    bool converged_{false};              ///< Tolerance reached.
    double max_error_{0.0};              ///< Max error on the samples.
    double rms_error_{0.0};              ///< RMS error on the samples.
};

} // namespace numina::approxima
