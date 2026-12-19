/**
 * @file rational.hpp
 * @brief Rational approximation R(x) = P(x) / Q(x) of a sample set, with Lawson reweighting.
 *
 * P has Chebyshev degree m, Q has degree n with its constant coefficient fixed to 1, which
 * removes the scale freedom. Fitting R directly is nonlinear. The code uses the linearised
 * form P(t_i) - y_i Q(t_i) = y_i, solved by weighted least squares, and iterates:
 *
 * - The weights are lambda_i / Q_prev(t_i)^2, which turn the linear residual back into the
 *   true error e_i = y_i - R(t_i) at a fixed point.
 * - Lawson's update lambda_i <- lambda_i |e_i| (normalised) moves weight toward the samples
 *   with the largest error. For linear problems this converges to the minimax solution.
 *
 * Limits, stated plainly:
 * - The rational problem is not linear, so the linearisation is only approximate. The
 *   iteration is not guaranteed to reach the minimax rational function.
 * - The best iterate by maximum error is kept, and its value is reported (max_error()).
 * - Q can vanish inside the domain, which makes R have a pole. evaluate() reports
 *   numerical_instability at a pole. The fit does not prevent poles.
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

/** @brief Iteration control for the rational fit. */
struct RationalControl {
    std::size_t max_iterations{200};       ///< Reweighting steps.
    double relative_tolerance{1.0e-9};     ///< Stop when the max error changes by less than this, relatively.
};

/**
 * @brief Rational function P/Q of given numerator and denominator degrees, fitted to samples.
 * @tparam X Coordinate type (arithmetic).
 * @tparam Y Ordinate type (floating point).
 */
template<Coordinate X, std::floating_point Y>
class RationalApproximation {
public:
    /**
     * @brief Fits R = P/Q with numerator degree @p numerator_degree and denominator degree
     *        @p denominator_degree. Needs at least (m + 1) + n samples.
     * @return The fit, or invalid_input for too few samples, singular_system if the first
     *         linear problem is singular, numerical_instability if no iterate is usable.
     */
    static Result<RationalApproximation> fit(const SampleSet<X, Y>& data,
                                             std::size_t numerator_degree,
                                             std::size_t denominator_degree,
                                             EvaluationOptions options = {},
                                             RationalControl control = {}) {
        const auto& s = data.samples();
        const std::size_t ms = s.size();
        const std::size_t mp = numerator_degree + 1;     // numerator coefficients
        const std::size_t nq = denominator_degree;       // free denominator coefficients q_1..q_n
        const std::size_t unknowns = mp + nq;
        if (ms < unknowns)
            return std::unexpected(Error{ErrorCode::invalid_input,
                "Rational fit needs at least (m + 1) + n samples"});

        const double lo = static_cast<double>(s.front().x);
        const double hi = static_cast<double>(s.back().x);
        const double half = 0.5 * (hi - lo);
        if (!(half > 0.0) || !std::isfinite(half))
            return std::unexpected(Error{ErrorCode::invalid_input, "Sample domain must have finite positive width"});
        const detail::ScaledDomain domain{0.5 * (lo + hi), half};

        const std::size_t width = std::max(mp, nq + 1);  // Chebyshev terms needed per sample
        std::vector<double> tau(ms * width);
        std::vector<double> t(ms), y(ms);
        for (std::size_t i = 0; i < ms; ++i) {
            t[i] = domain.to_t(static_cast<double>(s[i].x));
            y[i] = static_cast<double>(s[i].y);
            detail::chebyshev_row(t[i], width, &tau[i * width]);
        }

        std::vector<double> lambda(ms, 1.0 / static_cast<double>(ms));  // Lawson weights, sum 1
        std::vector<double> q_prev(ms, 1.0);                             // Q from the previous step
        std::vector<double> numerator(mp), denominator(nq + 1);
        std::vector<double> best_numerator, best_denominator;
        double best_max = std::numeric_limits<double>::infinity();
        double previous_max = std::numeric_limits<double>::infinity();
        bool converged = false;
        std::size_t iterations = 0;

        for (std::size_t iter = 0; iter < control.max_iterations; ++iter) {
            iterations = iter + 1;

            // Linearised system, row i:  sum_j p_j T_j(t_i) - y_i sum_{j>=1} q_j T_j(t_i) = y_i,
            // scaled by sqrt(lambda_i / Q_prev_i^2).
            std::vector<double> a(ms * unknowns);
            std::vector<double> b(ms);
            for (std::size_t i = 0; i < ms; ++i) {
                const double weight = lambda[i] / (q_prev[i] * q_prev[i]);
                const double scale = std::sqrt(weight);
                const double* row = &tau[i * width];
                for (std::size_t j = 0; j < mp; ++j) a[i * unknowns + j] = scale * row[j];
                for (std::size_t j = 1; j <= nq; ++j)
                    a[i * unknowns + mp + j - 1] = -scale * y[i] * row[j];
                b[i] = scale * y[i];
            }
            auto x = detail::solve_least_squares(std::move(a), std::move(b), ms, unknowns);
            if (!x) {
                if (best_numerator.empty()) return std::unexpected(x.error());
                break;
            }

            std::copy(x->begin(), x->begin() + static_cast<std::ptrdiff_t>(mp), numerator.begin());
            denominator[0] = 1.0;
            for (std::size_t j = 1; j <= nq; ++j) denominator[j] = (*x)[mp + j - 1];

            // True error on the samples, and Q at the samples.
            std::vector<double> q_now(ms), error(ms);
            bool pole_on_sample = false;
            double max_error = 0.0;
            for (std::size_t i = 0; i < ms; ++i) {
                const double P = detail::clenshaw(numerator.data(), mp, t[i]);
                const double Q = detail::clenshaw(denominator.data(), nq + 1, t[i]);
                q_now[i] = Q;
                if (!(std::fabs(Q) > 0.0) || !std::isfinite(Q)) { pole_on_sample = true; break; }
                error[i] = y[i] - P / Q;
                max_error = std::max(max_error, std::fabs(error[i]));
            }
            if (pole_on_sample || !std::isfinite(max_error)) break;

            if (max_error < best_max) {
                best_max = max_error;
                best_numerator = numerator;
                best_denominator = denominator;
            }
            if (max_error == 0.0) { converged = true; break; }
            if (std::isfinite(previous_max) && previous_max - max_error <= control.relative_tolerance * max_error) {
                converged = true;
                break;
            }
            previous_max = max_error;

            // Lawson update, normalised. A floor keeps every weight positive.
            double total = 0.0;
            for (std::size_t i = 0; i < ms; ++i) {
                lambda[i] *= std::fabs(error[i]);
                total += lambda[i];
            }
            if (!(total > 0.0)) { converged = true; break; }
            for (std::size_t i = 0; i < ms; ++i)
                lambda[i] = std::max(lambda[i] / total, 1.0e-30);
            q_prev = q_now;
        }

        if (best_numerator.empty())
            return std::unexpected(Error{ErrorCode::numerical_instability,
                "Rational iteration produced no usable approximant"});

        return RationalApproximation(std::move(best_numerator), std::move(best_denominator),
                                     domain, options, data, iterations, converged);
    }

    /** @brief Value R(q) under the extrapolation policy. Reports numerical_instability at a pole. */
    Result<Y> evaluate(X q) const {
        auto plan = detail::plan_query(static_cast<double>(q), domain_, options_.extrapolation);
        if (!plan) return std::unexpected(plan.error());
        const double P = detail::clenshaw(numerator_.data(), numerator_.size(), plan->t);
        const double Q = detail::clenshaw(denominator_.data(), denominator_.size(), plan->t);
        if (!(std::fabs(Q) > 0.0))
            return std::unexpected(Error{ErrorCode::numerical_instability,
                "Rational approximant has a pole at this point"});
        const double value = P / Q;
        if (!std::isfinite(value))
            return std::unexpected(Error{ErrorCode::numerical_instability, "Rational evaluation is not finite"});
        return static_cast<Y>(value);
    }

    /** @brief dR/dx = (P' Q - P Q') / Q^2. Zero where the query was clamped. */
    Result<Y> derivative(X q) const {
        auto plan = detail::plan_query(static_cast<double>(q), domain_, options_.extrapolation);
        if (!plan) return std::unexpected(plan.error());
        if (plan->constant) return static_cast<Y>(0.0);
        const double P = detail::clenshaw(numerator_.data(), numerator_.size(), plan->t);
        const double Q = detail::clenshaw(denominator_.data(), denominator_.size(), plan->t);
        const double dP = detail::clenshaw_derivative(numerator_.data(), numerator_.size(), plan->t);
        const double dQ = detail::clenshaw_derivative(denominator_.data(), denominator_.size(), plan->t);
        if (!(std::fabs(Q) > 0.0))
            return std::unexpected(Error{ErrorCode::numerical_instability,
                "Rational approximant has a pole at this point"});
        const double value = (dP * Q - P * dQ) / (Q * Q) / domain_.half_width;
        if (!std::isfinite(value))
            return std::unexpected(Error{ErrorCode::numerical_instability, "Rational derivative is not finite"});
        return static_cast<Y>(value);
    }

    /** @brief Numerator degree m. */
    std::size_t numerator_degree() const noexcept { return numerator_.size() - 1; }
    /** @brief Denominator degree n. */
    std::size_t denominator_degree() const noexcept { return denominator_.size() - 1; }
    /** @brief Chebyshev coefficients of P in t. */
    const std::vector<double>& numerator() const noexcept { return numerator_; }
    /** @brief Chebyshev coefficients of Q in t, with constant term 1. */
    const std::vector<double>& denominator() const noexcept { return denominator_; }
    /** @brief Largest absolute error |y_i - R(x_i)| over the samples; the best iterate's value. */
    double max_error() const noexcept { return max_error_; }
    /** @brief Root-mean-square error over the samples. */
    double rms_error() const noexcept { return rms_error_; }
    /** @brief Reweighting steps performed. */
    std::size_t iterations() const noexcept { return iterations_; }
    /** @brief True when the iteration met its tolerance, not merely its step limit. */
    bool converged() const noexcept { return converged_; }
    /** @brief Lower bound of the fitted domain. */
    double domain_min() const noexcept { return domain_.lower(); }
    /** @brief Upper bound of the fitted domain. */
    double domain_max() const noexcept { return domain_.upper(); }

private:
    /// @brief Stores the numerator and denominator coefficients and the convergence information.
    RationalApproximation(std::vector<double> numerator, std::vector<double> denominator,
                          detail::ScaledDomain domain, EvaluationOptions options,
                          const SampleSet<X, Y>& data, std::size_t iterations, bool converged)
        : numerator_(std::move(numerator)), denominator_(std::move(denominator)), domain_(domain),
          options_(options), iterations_(iterations), converged_(converged) {
        double sum_squares = 0.0;
        for (const auto& sample : data.samples()) {
            const double t = domain_.to_t(static_cast<double>(sample.x));
            const double P = detail::clenshaw(numerator_.data(), numerator_.size(), t);
            const double Q = detail::clenshaw(denominator_.data(), denominator_.size(), t);
            const double e = static_cast<double>(sample.y) - P / Q;
            max_error_ = std::max(max_error_, std::fabs(e));
            sum_squares += e * e;
        }
        rms_error_ = std::sqrt(sum_squares / static_cast<double>(data.size()));
    }

    std::vector<double> numerator_;      ///< Chebyshev coefficients of P.
    std::vector<double> denominator_;    ///< Chebyshev coefficients of Q, constant term 1.
    detail::ScaledDomain domain_{};      ///< Map from x to t.
    EvaluationOptions options_{};        ///< Extrapolation policy.
    std::size_t iterations_{0};          ///< Reweighting steps.
    bool converged_{false};              ///< Tolerance met.
    double max_error_{0.0};              ///< Max error on the samples.
    double rms_error_{0.0};              ///< RMS error on the samples.
};

} // namespace numina::approxima
