/**
 * @file linear.hpp
 * @brief Piecewise linear interpolation over an ordered set of samples.
 */
#pragma once
#include <expected>
#include "../data/sample_set.hpp"
#include "../core/policies.hpp"
#include "../search/interval.hpp"
#include <vector>
#include <cmath>

namespace numina::approxima {
/// Piecewise linear interpolation.
/// @details On the cell \f$[x_i,x_{i+1}]\f$, with \f$h_i=x_{i+1}-x_i\f$ and \f$t=(q-x_i)/h_i\f$:
/// \f[ f(q) = (1-t)\,y_i + t\,y_{i+1}, \qquad f'(q)=\frac{y_{i+1}-y_i}{h_i}. \f]
/// The integral is exact. On each piece of the cell that the integration interval covers, with
/// \f$[x_L,x_R]\f$ the part of the cell inside the interval, \f$u\f$ the offsets from \f$x_i\f$
/// and slope \f$(y_{i+1}-y_i)/h_i\f$,
/// \f$\int_{x_L}^{x_R} f = y_i\,(x_R-x_L)+\text{slope}\,\frac{u_1^2-u_0^2}{2}\f$. The derivative is discontinuous at the nodes.
/// @see EvaluationOptions, SampleSet
template<Coordinate X, class Y>
requires InterpolationOrdinate<Y>
class LinearInterpolator {
public:
    /// Builds the interpolant from a validated sample set. Cost is O(n) for the coordinate copy.
    /// @param data Validated samples, at least two.
    /// @param options Out-of-domain policy.
    explicit LinearInterpolator(SampleSet<X,Y> data, EvaluationOptions options = {})
        : data_(std::move(data)), options_(options) {}
    /// Value at q. Cell search is a binary search, so one query costs O(log n).
    /// @return The value, or an Error (invalid_input, out_of_range, numerical_instability).
    Result<Y> evaluate(X q) const {
        const auto& s=data_.samples();
        if (!std::isfinite(static_cast<double>(q))) return std::unexpected(Error{ErrorCode::invalid_input,"Query coordinate is not finite"});
        if ((q<s.front().x || q>s.back().x) && options_.extrapolation==Extrapolation::reject)
            return std::unexpected(Error{ErrorCode::out_of_range,"Query is outside interpolation domain"});
        if (options_.extrapolation==Extrapolation::clamp) {
            if(q<=s.front().x) return s.front().y;
            if(q>=s.back().x) return s.back().y;
        }
        const auto i=search::interval(coordinates_,q);
        const double t=(static_cast<double>(q)-static_cast<double>(s[i].x))/
                       (static_cast<double>(s[i+1].x)-static_cast<double>(s[i].x));
        Y result = s[i].y*(1.0-t)+s[i+1].y*t;
        if (!detail::finite_value(result))
            return std::unexpected(Error{ErrorCode::numerical_instability,"Interpolation result is not finite"});
        return result;
    }
    /// First derivative: the slope of the cell that contains q. Under clamp, zero outside the domain.
    Result<Y> derivative(X q) const {
        const auto& s=data_.samples();
        if (!std::isfinite(static_cast<double>(q)))
            return std::unexpected(Error{ErrorCode::invalid_input,"Query coordinate is not finite"});
        if ((q<s.front().x || q>s.back().x) && options_.extrapolation==Extrapolation::reject)
            return std::unexpected(Error{ErrorCode::out_of_range,"Query is outside interpolation domain"});
        // Under clamp the evaluated function is constant outside the domain, so its
        // derivative is zero there. This matches the cubic spline, Newton, PCHIP and Akima.
        if (options_.extrapolation==Extrapolation::clamp && (q<s.front().x || q>s.back().x))
            return s.front().y*0.0;
        const auto i=search::interval(coordinates_,q);
        Y result = (s[i+1].y-s[i].y)/(static_cast<double>(s[i+1].x)-static_cast<double>(s[i].x));
        if (!detail::finite_value(result))
            return std::unexpected(Error{ErrorCode::numerical_instability,"Derivative result is not finite"});
        return result;
    }
    // Exact integral of the piecewise-linear interpolant. The result is
    // oriented: integral(b,a) == -integral(a,b).
    /// Exact integral over [a, b] by the piece formula described in the class.
    /// @return The integral, oriented as integral(b, a) == -integral(a, b).
    [[nodiscard]] Result<Y> integral(X a, X b) const {
        if (!std::isfinite(static_cast<double>(a)) || !std::isfinite(static_cast<double>(b)))
            return std::unexpected(Error{ErrorCode::invalid_input,"Integration limits must be finite"});
        if (a == b) return data_[0].y * 0.0;
        if (b < a) {
            auto reversed = integral(b, a);
            if (!reversed) return std::unexpected(reversed.error());
            return reversed.value() * -1.0;
        }
        const auto& s = data_.samples();
        if (options_.extrapolation == Extrapolation::reject &&
            (a < s.front().x || b > s.back().x))
            return std::unexpected(Error{ErrorCode::out_of_range,"Integration interval is outside interpolation domain"});
        Y total = s.front().y * 0.0;
        double left = static_cast<double>(a);
        const double right = static_cast<double>(b);
        const double x0 = static_cast<double>(s.front().x);
        const double xn = static_cast<double>(s.back().x);
        if (left < x0) {
            const double end = std::min(right, x0);
            if (options_.extrapolation == Extrapolation::clamp) total = total + s.front().y * (end-left);
            else {
                const double slope = (s[1].y-s[0].y)/(static_cast<double>(s[1].x)-x0);
                const double u0=left-x0, u1=end-x0;
                total = total + s.front().y*(u1-u0) + slope*((u1*u1-u0*u0)*0.5);
            }
            left=end;
        }
        while (left < right && left < xn) {
            const auto i=search::interval(coordinates_, static_cast<X>(left));
            const double xL=std::max(left,static_cast<double>(s[i].x));
            const double xR=std::min(right,static_cast<double>(s[i+1].x));
            const double h=static_cast<double>(s[i+1].x)-static_cast<double>(s[i].x);
            const Y slope=(s[i+1].y-s[i].y)/h;
            const double u0=xL-static_cast<double>(s[i].x), u1=xR-static_cast<double>(s[i].x);
            total=total+s[i].y*(xR-xL)+slope*((u1*u1-u0*u0)*0.5);
            left=xR;
        }
        if (left < right) {
            if (options_.extrapolation == Extrapolation::clamp) total=total+s.back().y*(right-left);
            else {
                const std::size_t i=s.size()-2;
                const double h=static_cast<double>(s.back().x)-static_cast<double>(s[i].x);
                const Y slope=(s.back().y-s[i].y)/h;
                const double u0=left-xn, u1=right-xn;
                total=total+s.back().y*(u1-u0)+slope*((u1*u1-u0*u0)*0.5);
            }
        }
        if (!detail::finite_value(total))
            return std::unexpected(Error{ErrorCode::numerical_instability,"Integral result is not finite"});
        return total;
    }
private:
    SampleSet<X,Y> data_; ///< Copy of the samples, owned by the interpolator.
    EvaluationOptions options_; ///< Evaluation options: extrapolation policy and related settings.
    std::vector<X> coordinates_ = [&]{ std::vector<X> v; v.reserve(data_.size()); for(const auto& p:data_.samples()) v.push_back(p.x); return v; }(); ///< Abscissae of the samples, cached for the interval search.
};
}
