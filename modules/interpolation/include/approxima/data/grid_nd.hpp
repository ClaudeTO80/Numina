/**
 * @file grid_nd.hpp
 * @brief Regular N-dimensional grid of values with one coordinate axis per dimension.
 */
#pragma once
#include <expected>
#include "../core/result.hpp"
#include "../core/concepts.hpp"
#include <array>
#include <vector>
#include <limits>
#include <cmath>

namespace numina::approxima {
/**
 * @brief Structured N-dimensional grid of values.
 *
 * Values are stored in row-major order: the first axis varies slowest and the
 * last axis fastest. The value at multi-index (i_0, ..., i_{N-1}) is at flat
 * index ((i_0 * n_1 + i_1) * n_2 + ...) + i_{N-1}, where n_d is the length of axis d.
 *
 * @tparam X Coordinate type (arithmetic).
 * @tparam N Number of dimensions.
 * @tparam Y Value type.
 */
template<Coordinate X, std::size_t N, class Y>
/// Structured N-dimensional grid of values.
/// @details The grid is the tensor product of N strictly increasing axes. Values are stored
/// in row-major order: the first axis varies slowest, the last fastest, so the value at
/// multi-index \f$(i_0,\ldots,i_{N-1})\f$ is at flat position
/// \f$\sum_d i_d\prod_{e>d} n_e\f$, with \f$n_e\f$ the size of axis e.
/// @tparam X Coordinate type. @tparam N Dimension. @tparam Y Ordinate type.
/// @see MultilinearInterpolator
class GridND {
public:
    /// One strictly increasing coordinate vector per dimension.
    using axes_type=std::array<std::vector<X>,N>;
    /// Validates the axes and the value count, and builds the grid.
    /// @param axes One coordinate vector per dimension, each strictly increasing with at least two points.
    /// @param values Row-major values, with size equal to the product of the axis sizes.
    /// @return The grid, or an Error if the axes or the value count are invalid.
    static Result<GridND> create(axes_type axes, std::vector<Y> values) {
        std::size_t count=1;
        for(const auto& a:axes) {
            if(a.size()<2) return std::unexpected(Error{ErrorCode::invalid_grid,"Every grid axis needs at least two coordinates"});
            for(std::size_t i=0;i<a.size();++i) {
                const double coordinate = static_cast<double>(a[i]);
                if(!std::isfinite(coordinate)) return std::unexpected(Error{ErrorCode::invalid_grid,"Grid coordinates must be finite and representable in double precision"});
                if(i && !(a[i]>a[i-1])) return std::unexpected(Error{ErrorCode::invalid_grid,"Grid axes must be strictly increasing"});
                if(i) {
                    const double spacing = coordinate - static_cast<double>(a[i-1]);
                    if(!std::isfinite(spacing) || spacing <= 0.0)
                        return std::unexpected(Error{ErrorCode::invalid_grid,"Grid spacing must be finite and positive in double precision"});
                }
            }
            if(count>std::numeric_limits<std::size_t>::max()/a.size()) return std::unexpected(Error{ErrorCode::invalid_grid,"Grid size overflow"});
            count*=a.size();
        }
        if(values.size()!=count) return std::unexpected(Error{ErrorCode::invalid_grid,"Value count does not match grid dimensions"});
        for (const auto& value : values)
            if (!detail::finite_value(value))
                return std::unexpected(Error{ErrorCode::invalid_grid,"Grid values must contain only finite values"});
        return GridND(std::move(axes),std::move(values));
    }
    /// The coordinate vectors of the grid.
    const axes_type& axes() const noexcept { return axes_; }
    /// The values in row-major order.
    const std::vector<Y>& values() const noexcept { return values_; }
private:
    /// @brief Builds the grid from validated axes and values, with sizes checked by the caller.
    GridND(axes_type a,std::vector<Y> v):axes_(std::move(a)),values_(std::move(v)){}
    axes_type axes_;          ///< Coordinate axes of the grid, one per dimension.
    std::vector<Y> values_;   ///< Values of the grid, in row-major order.
};
}
