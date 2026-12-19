/**
 * @file multilinear.hpp
 * @brief Multilinear interpolation on a regular N-dimensional grid.
 */
#pragma once
#include <expected>
#include "../data/grid_nd.hpp"
#include "../core/policies.hpp"
#include <array>
#include <algorithm>
#include <cmath>

namespace numina::approxima {
/// Multilinear interpolation on a structured N-dimensional grid.
/// @details For a query \f$q\f$ inside a cell with corners \f$v_c\f$, the value is the tensor product
/// \f[
///   f(q) = \sum_{c\in\{0,1\}^N} v_{c}\, \prod_{d=1}^{N} \bigl(t_d\bigr)^{c_d}\bigl(1-t_d\bigr)^{1-c_d},
///   \qquad t_d = \frac{q_d - a_{d,i_d}}{a_{d,i_d+1}-a_{d,i_d}},
/// \f]
/// where \f$a_{d,i}\f$ are the axis nodes and \f$i_d\f$ the cell index along axis d.
/// For N = 1 this is the piecewise linear interpolant. Cost is \f$2^N\f$ multiplications per query.
/// @see GridND, EvaluationOptions
template<Coordinate X, std::size_t N, class Y>
requires (N>0 && N<sizeof(std::size_t)*8 && InterpolationOrdinate<Y>)
class MultilinearInterpolator {
public:
    /// Takes ownership of the grid; the interpolator holds it by value.
    /// @param grid The structured grid to interpolate.
    /// @param options Out-of-domain policy, applied per dimension.
    explicit MultilinearInterpolator(GridND<X,N,Y> grid, EvaluationOptions options={})
        : grid_(std::move(grid)),options_(options) {}
    /// Interpolates at a point of the grid domain.
    /// @param q One coordinate per dimension.
    /// @return The interpolated value, or an Error: invalid_input for a non-finite coordinate,
    /// out_of_range for an outside point under the reject policy, or numerical_instability.
    Result<Y> evaluate(const std::array<X,N>& q) const {
        const auto& axes=grid_.axes(); std::array<std::size_t,N> cell{}; std::array<double,N> t{};
        for(std::size_t d=0;d<N;++d) {
            if(!std::isfinite(static_cast<double>(q[d]))) return std::unexpected(Error{ErrorCode::invalid_input,"Query coordinate is not finite"});
            const auto& a=axes[d];
            if((q[d]<a.front() || q[d]>a.back()) && options_.extrapolation==Extrapolation::reject)
                return std::unexpected(Error{ErrorCode::out_of_range,"Query is outside grid domain"});
            X qc=q[d];
            if(options_.extrapolation==Extrapolation::clamp) qc=std::clamp(qc,a.front(),a.back());
            auto it=std::upper_bound(a.begin(),a.end(),qc);
            cell[d]=(it==a.begin()?0:it==a.end()?a.size()-2:static_cast<std::size_t>(it-a.begin()-1));
            t[d]=(static_cast<double>(qc)-static_cast<double>(a[cell[d]]))/(static_cast<double>(a[cell[d]+1])-static_cast<double>(a[cell[d]]));
        }
        const auto& dims=grid_.axes(); const auto& vals=grid_.values();
        Y result=vals.front()*0.0;
        for(std::size_t mask=0;mask<(std::size_t{1}<<N);++mask) {
            std::size_t flat=0; double weight=1.0;
            for(std::size_t d=0;d<N;++d) {
                const bool upper=(mask&(std::size_t{1}<<d))!=0;
                const std::size_t index=cell[d]+(upper?1:0);
                weight*=upper?t[d]:(1.0-t[d]);
                flat=flat*dims[d].size()+index;
            }
            result=result+vals[flat]*weight;
        }
        if(!detail::finite_value(result))
            return std::unexpected(Error{ErrorCode::numerical_instability,"Multilinear evaluation produced a non-finite value"});
        return result;
    }
private:
    GridND<X,N,Y> grid_;         ///< Grid of sample values.
    EvaluationOptions options_;  ///< Evaluation options.
};
}
