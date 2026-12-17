#pragma once
#include <expected>
#include "../data/grid_nd.hpp"
#include "../core/policies.hpp"
#include <array>
#include <algorithm>
#include <cmath>

namespace numina::approxima {
template<Coordinate X, std::size_t N, class Y>
requires (N>0 && N<sizeof(std::size_t)*8 && InterpolationOrdinate<Y>)
class MultilinearInterpolator {
public:
    explicit MultilinearInterpolator(GridND<X,N,Y> grid, EvaluationOptions options={})
        : grid_(std::move(grid)),options_(options) {}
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
private: GridND<X,N,Y> grid_; EvaluationOptions options_;
};
}
