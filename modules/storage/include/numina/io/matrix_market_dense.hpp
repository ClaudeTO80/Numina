/**
 * @file matrix_market_dense.hpp
 * @brief Read and write dense matrices in the Matrix Market `array` format.
 *
 * Supported: `matrix array` with field `real` or `integer`, and symmetry
 * `general`, `symmetric` or `skew-symmetric`. Values are listed column by
 * column. Symmetric files store the lower triangle (including the diagonal),
 * skew-symmetric files the strictly lower triangle. Values may be spread over
 * any number of lines, as the format allows.
 *
 * This header depends on DenseMatrix, which needs std::mdspan. The sparse
 * reader in matrix_market.hpp does not, so it is kept separate.
 */
#ifndef NUMINA_IO_MATRIX_MARKET_DENSE_HPP
#define NUMINA_IO_MATRIX_MARKET_DENSE_HPP

#include "numina/dense_matrix.hpp"
#include "numina/io/detail.hpp"
#include "numina/io/io_error.hpp"
#include "numina/io/matrix_market.hpp"

#include <algorithm>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <fstream>
#include <istream>
#include <limits>
#include <ostream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace numina::io::matrix_market {

/**
 * @brief Options for reading a dense array file.
 */
struct DenseReadOptions {
    /// If true, a symmetric or skew-symmetric file is expanded to the full matrix.
    /// If false, only the stored triangle is kept; the other triangle is zero.
    bool expand_symmetric = true;
};

/**
 * @brief Reads a dense matrix from a Matrix Market array stream.
 */
template <typename T>
[[nodiscard]] std::expected<numina::matrix::DenseMatrix<T>, ParseError>
read_dense(std::istream& in, const DenseReadOptions& opts = {});

/**
 * @brief Reads a dense matrix from a file.
 */
template <typename T>
[[nodiscard]] std::expected<numina::matrix::DenseMatrix<T>, ParseError>
read_dense(const std::filesystem::path& file, const DenseReadOptions& opts = {});

/**
 * @brief Writes a dense matrix as `matrix array real general` (or `integer` for integral T).
 *
 * Values are written column by column, one per line, in the shortest form that
 * reads back to the same value.
 */
template <typename T>
[[nodiscard]] std::expected<void, IoError>
write_dense(std::ostream& out, const numina::matrix::DenseMatrix<T>& A);

// ---------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------

template <typename T>
[[nodiscard]] std::expected<numina::matrix::DenseMatrix<T>, ParseError>
read_dense(std::istream& in, const DenseReadOptions& opts) {
    using Dense = numina::matrix::DenseMatrix<T>;
    using io::detail::make_error;
    using io::detail::parse_integer;
    using io::detail::parse_value;
    using io::detail::to_io_error;

    io::detail::LineSource src(in);
    std::string line;
    if (!src.next(line)) {
        return std::unexpected(make_error(IoError::unexpected_eof, 0, "empty input"));
    }
    auto banner = detail::parse_banner(line, src.line_no());
    if (!banner) {
        return std::unexpected(banner.error());
    }
    if (banner->format != detail::Format::array) {
        return std::unexpected(make_error(IoError::unsupported_type, src.line_no(),
                                          "coordinate format: use read()"));
    }
    if (banner->field == detail::Field::pattern) {
        return std::unexpected(make_error(IoError::bad_header, src.line_no(),
                                          "pattern field is not valid for the array format"));
    }
    const bool is_general = banner->symmetry == detail::Symmetry::general;
    const bool is_skew = banner->symmetry == detail::Symmetry::skew;

    if (!detail::next_data_line(src, line)) {
        return std::unexpected(make_error(IoError::unexpected_eof, src.line_no(), "missing size line"));
    }
    const auto size_tok = io::detail::split_ws(line);
    std::size_t rows = 0;
    std::size_t cols = 0;
    if (size_tok.size() != 2 || !parse_integer(size_tok[0], rows) || !parse_integer(size_tok[1], cols)) {
        return std::unexpected(make_error(IoError::bad_header, src.line_no(),
                                          "size line must be 'rows cols'"));
    }
    if (!is_general && rows != cols) {
        return std::unexpected(make_error(IoError::invalid_structure, src.line_no(),
                                          "symmetric matrix must be square"));
    }
    if (cols != 0 && rows > std::numeric_limits<std::size_t>::max() / cols) {
        return std::unexpected(make_error(IoError::index_overflow, src.line_no(),
                                          "rows * cols overflows"));
    }

    // Number of stored values: full, lower triangle with diagonal, or strictly lower.
    std::size_t count = 0;
    if (is_general) {
        count = rows * cols;
    } else if (is_skew) {
        count = rows == 0 ? 0 : rows * (rows - 1) / 2;
    } else {
        count = rows * (rows + 1) / 2;
    }

    std::vector<T> values;
    values.reserve(std::min<std::size_t>(count, std::size_t{1} << 24));
    while (values.size() < count) {
        if (!detail::next_data_line(src, line)) {
            return std::unexpected(make_error(IoError::unexpected_eof, src.line_no(),
                                              "expected " + std::to_string(count) + " values, found " +
                                                  std::to_string(values.size())));
        }
        for (std::string_view tok : io::detail::split_ws(line)) {
            if (values.size() == count) {
                return std::unexpected(make_error(IoError::count_mismatch, src.line_no(),
                                                  "data after the declared values"));
            }
            T v{};
            if (!parse_value(tok, v)) {
                return std::unexpected(make_error(IoError::bad_token, src.line_no(), std::string(tok)));
            }
            values.push_back(v);
        }
    }
    while (src.next(line)) {
        const auto t = io::detail::trim(line);
        if (!t.empty() && t.front() != '%') {
            return std::unexpected(make_error(IoError::count_mismatch, src.line_no(),
                                              "data after the declared values"));
        }
    }

    Dense out;
    if (auto r = out.resize(rows, cols); !r) {
        return std::unexpected(make_error(to_io_error(r.error()), 0, "cannot allocate matrix"));
    }
    for (std::size_t j = 0; j < cols; ++j) {
        for (std::size_t i = 0; i < rows; ++i) {
            out(i, j) = T{0};
        }
    }

    std::size_t k = 0;
    if (is_general) {
        for (std::size_t j = 0; j < cols; ++j) {
            for (std::size_t i = 0; i < rows; ++i) {
                out(i, j) = values[k++];
            }
        }
    } else {
        // Stored triangle, column by column: diagonal included for symmetric,
        // strictly below the diagonal for skew-symmetric.
        for (std::size_t j = 0; j < rows; ++j) {
            const std::size_t first = is_skew ? j + 1 : j;
            for (std::size_t i = first; i < rows; ++i) {
                const T v = values[k++];
                out(i, j) = v;
                if (opts.expand_symmetric) {
                    out(j, i) = is_skew ? -v : v;
                }
            }
        }
    }
    return std::move(out);
}

template <typename T>
[[nodiscard]] std::expected<numina::matrix::DenseMatrix<T>, ParseError>
read_dense(const std::filesystem::path& file, const DenseReadOptions& opts) {
    std::ifstream in(file);
    if (!in) {
        return std::unexpected(io::detail::make_error(IoError::open_failed, 0, file.string()));
    }
    return read_dense<T>(in, opts);
}

template <typename T>
[[nodiscard]] std::expected<void, IoError>
write_dense(std::ostream& out, const numina::matrix::DenseMatrix<T>& A) {
    out << "%%MatrixMarket matrix array " << (std::is_integral_v<T> ? "integer" : "real")
        << " general\n";
    out << A.rows() << ' ' << A.cols() << '\n';
    for (std::size_t j = 0; j < A.cols(); ++j) {
        for (std::size_t i = 0; i < A.rows(); ++i) {
            io::detail::write_value(out, A(i, j));
            out << '\n';
        }
    }
    if (!out) {
        return std::unexpected(IoError::write_failed);
    }
    return {};
}

} // namespace numina::io::matrix_market

#endif // NUMINA_IO_MATRIX_MARKET_DENSE_HPP
