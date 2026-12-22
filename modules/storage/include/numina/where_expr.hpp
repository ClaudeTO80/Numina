/**
 * @file where_expr.hpp
 * @brief Text predicates for find() and where(), evaluated with ExprTk.
 *
 * Requires ExprTk: link the target Numina::exprtk (CMake option NUMINA_EXPRTK,
 * see cmake/NuminaExprTk.cmake). This header is separate from where.hpp so that
 * the storage module stays dependency-free by default.
 *
 * The expression sees a single variable, x, bound to the element value as a
 * double. An element matches when the expression is nonzero at x. Any other
 * identifier, such as i or j, fails to compile: if the position could appear in
 * the expression, the value at an implicit zero would depend on where it sits,
 * and the O(nnz) shortcut for sparse operands would no longer be valid.
 *
 * Element types: arithmetic types only, converted to double.
 *
 * Because the expression is compiled first, these functions return
 * std::expected even for find() on dense matrices. A parse error or an unknown
 * symbol gives Error::expression_error.
 *
 * Sparse cost rules are the same as in where.hpp: O(nnz) when the expression is
 * zero at x = 0, O(rows * cols) when it is nonzero there.
 */
#ifndef NUMINA_WHERE_EXPR_HPP
#define NUMINA_WHERE_EXPR_HPP

#include <cstddef>
#include <expected>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <exprtk.hpp>

#include "numina/dense_matrix.hpp"
#include "numina/error.hpp"
#include "numina/sparse_matrix.hpp"
#include "numina/where.hpp"

namespace numina::matrix {

namespace detail_expr {

/**
 * @brief One compiled expression in x, usable as a predicate.
 * @details Heap-allocated by compile(): ExprTk keeps pointers to the symbol
 * table and to x, so the object must not move.
 */
class Predicate {
public:
    /// Compiles the text. Fails with Error::expression_error.
    [[nodiscard]] static std::expected<std::unique_ptr<Predicate>, Error>
    compile(std::string_view text) {
        auto p = std::make_unique<Predicate>();
        if (!p->symbols_.add_variable("x", p->x_)) {
            return std::unexpected(Error::expression_error);
        }
        p->expr_.register_symbol_table(p->symbols_);
        exprtk::parser<double> parser;
        if (!parser.compile(std::string(text), p->expr_)) {
            return std::unexpected(Error::expression_error);
        }
        return std::move(p);
    }

    /// True if the compiled expression is nonzero at x = v.
    [[nodiscard]] bool operator()(double v) noexcept {
        x_ = v;
        return expr_.value() != 0.0;
    }

private:
    double x_ = 0.0;
    exprtk::symbol_table<double> symbols_;
    exprtk::expression<double> expr_;
};

}  // namespace detail_expr

/**
 * @brief Linear indices, column-major and sorted, of the elements where the expression is nonzero.
 * @param expr Expression in x, for example "x > 0" or "x * x - 1 >= 0".
 */
template <typename T>
    requires std::is_arithmetic_v<T>
[[nodiscard]] std::expected<std::vector<std::size_t>, Error>
find(const DenseMatrix<T>& a, std::string_view expr) {
    auto pred = detail_expr::Predicate::compile(expr);
    if (!pred) {
        return std::unexpected(pred.error());
    }
    detail_expr::Predicate& p = **pred;
    return find(a, [&p](const T& v) { return p(static_cast<double>(v)); });
}

/// 0/1 mask of a dense matrix from a text expression in x.
template <typename T>
    requires std::is_arithmetic_v<T>
[[nodiscard]] std::expected<DenseMatrix<int>, Error>
where(const DenseMatrix<T>& a, std::string_view expr) {
    auto pred = detail_expr::Predicate::compile(expr);
    if (!pred) {
        return std::unexpected(pred.error());
    }
    detail_expr::Predicate& p = **pred;
    return where(a, [&p](const T& v) { return p(static_cast<double>(v)); });
}

/// Linear indices, column-major and sorted, of the stored or implicit elements where the expression is nonzero.
template <typename T, typename I, Major M>
    requires std::is_arithmetic_v<T>
[[nodiscard]] std::expected<std::vector<std::size_t>, Error>
find(const CompressedMatrix<T, I, M>& a, std::string_view expr) {
    auto pred = detail_expr::Predicate::compile(expr);
    if (!pred) {
        return std::unexpected(pred.error());
    }
    detail_expr::Predicate& p = **pred;
    return find(a, [&p](const T& v) { return p(static_cast<double>(v)); });
}

/// 0/1 mask of a sparse matrix from a text expression in x.
template <typename T, typename I, Major M>
    requires std::is_arithmetic_v<T>
[[nodiscard]] std::expected<CompressedMatrix<int, I, M>, Error>
where(const CompressedMatrix<T, I, M>& a, std::string_view expr) {
    auto pred = detail_expr::Predicate::compile(expr);
    if (!pred) {
        return std::unexpected(pred.error());
    }
    detail_expr::Predicate& p = **pred;
    return where(a, [&p](const T& v) { return p(static_cast<double>(v)); });
}

}  // namespace numina::matrix

#endif  // NUMINA_WHERE_EXPR_HPP
