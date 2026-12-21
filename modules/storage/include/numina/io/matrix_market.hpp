/**
 * @file matrix_market.hpp
 * @brief Read and write sparse matrices in the NIST Matrix Market coordinate format.
 *
 * Supported: `matrix coordinate` with field `real`, `integer` or `pattern`, and
 * symmetry `general`, `symmetric` or `skew-symmetric`. The `complex` and
 * `hermitian` variants are rejected with IoError::unsupported_type. The dense
 * `array` format is handled by read_dense() in matrix_market_dense.hpp.
 *
 * Symmetric files store the lower triangle (row >= col). A stored entry in the
 * upper triangle is an error, because the mirror image would be ambiguous.
 * Indices are 1-based in the file and 0-based in memory.
 *
 * The module is header-only, like the rest of Numina.
 */
#ifndef NUMINA_IO_MATRIX_MARKET_HPP
#define NUMINA_IO_MATRIX_MARKET_HPP

#include "numina/io/detail.hpp"
#include "numina/io/io_error.hpp"
#include "numina/sparse_matrix.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <istream>
#include <limits>
#include <ostream>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace numina::io::matrix_market {

/**
 * @brief Options for reading.
 */
struct ReadOptions {
    /// If true, a symmetric or skew-symmetric file is expanded to the full matrix.
    /// If false, only the stored lower triangle is kept, and the result is
    /// the stored triangle, not the full matrix.
    bool expand_symmetric = true;
    /// If true, a repeated (row, col) entry is an error. If false, it is summed.
    bool reject_duplicates = true;
};

/**
 * @brief Reads a matrix from a Matrix Market stream.
 */
template <typename T, typename I, numina::matrix::Major M>
[[nodiscard]] std::expected<numina::matrix::CompressedMatrix<T, I, M>, ParseError>
read(std::istream& in, const ReadOptions& opts = {});

/**
 * @brief Reads a matrix from a file.
 */
template <typename T, typename I, numina::matrix::Major M>
[[nodiscard]] std::expected<numina::matrix::CompressedMatrix<T, I, M>, ParseError>
read(const std::filesystem::path& file, const ReadOptions& opts = {});

/**
 * @brief Writes a matrix as `matrix coordinate real general` (or `integer` for integral T).
 *
 * Values are written in the shortest form that reads back to the same value.
 */
template <typename T, typename I, numina::matrix::Major M>
[[nodiscard]] std::expected<void, IoError>
write(std::ostream& out, const numina::matrix::CompressedMatrix<T, I, M>& A);

// ---------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------

namespace detail {

enum class Field : std::uint8_t { real, integer, pattern };
enum class Symmetry : std::uint8_t { general, symmetric, skew };
enum class Format : std::uint8_t { coordinate, array };

struct Banner {
    Field field;
    Symmetry symmetry;
    Format format;
};

[[nodiscard]] inline std::expected<Banner, ParseError> parse_banner(std::string_view line,
                                                                    std::size_t no) {
    using io::detail::lower;
    using io::detail::make_error;
    using io::detail::split_ws;

    const auto tok = split_ws(line);
    if (tok.size() != 5 || lower(tok[0]) != "%%matrixmarket" || lower(tok[1]) != "matrix") {
        return std::unexpected(make_error(IoError::bad_header, no,
                                          "banner must be '%%MatrixMarket matrix <format> <field> <symmetry>'"));
    }
    const std::string format = lower(tok[2]);
    if (format != "coordinate" && format != "array") {
        return std::unexpected(make_error(IoError::bad_header, no, "unknown format '" + format + "'"));
    }

    Banner b{};
    b.format = format == "array" ? Format::array : Format::coordinate;
    const std::string field = lower(tok[3]);
    if (field == "real") {
        b.field = Field::real;
    } else if (field == "integer") {
        b.field = Field::integer;
    } else if (field == "pattern") {
        b.field = Field::pattern;
    } else if (field == "complex") {
        return std::unexpected(make_error(IoError::unsupported_type, no, "complex field"));
    } else {
        return std::unexpected(make_error(IoError::bad_header, no, "unknown field '" + field + "'"));
    }

    const std::string sym = lower(tok[4]);
    if (sym == "general") {
        b.symmetry = Symmetry::general;
    } else if (sym == "symmetric") {
        b.symmetry = Symmetry::symmetric;
    } else if (sym == "skew-symmetric") {
        b.symmetry = Symmetry::skew;
    } else if (sym == "hermitian") {
        return std::unexpected(make_error(IoError::unsupported_type, no, "hermitian symmetry"));
    } else {
        return std::unexpected(make_error(IoError::bad_header, no, "unknown symmetry '" + sym + "'"));
    }

    if (b.field == Field::pattern && b.symmetry == Symmetry::skew) {
        return std::unexpected(make_error(IoError::bad_header, no,
                                          "pattern field cannot be skew-symmetric"));
    }
    return b;
}

/// Reads lines until one that is neither blank nor a '%' comment.
[[nodiscard]] inline bool next_data_line(io::detail::LineSource& src, std::string& line) {
    while (src.next(line)) {
        const auto t = io::detail::trim(line);
        if (!t.empty() && t.front() != '%') {
            return true;
        }
    }
    return false;
}

} // namespace detail

template <typename T, typename I, numina::matrix::Major M>
[[nodiscard]] std::expected<numina::matrix::CompressedMatrix<T, I, M>, ParseError>
read(std::istream& in, const ReadOptions& opts) {
    using Matrix = numina::matrix::CompressedMatrix<T, I, M>;
    using Triplet = numina::matrix::Triplet<T>;
    using io::detail::make_error;
    using io::detail::parse_integer;
    using io::detail::parse_value;
    using io::detail::to_io_error;

    constexpr auto max_i = static_cast<std::size_t>(std::numeric_limits<I>::max());

    io::detail::LineSource src(in);
    std::string line;
    if (!src.next(line)) {
        return std::unexpected(make_error(IoError::unexpected_eof, 0, "empty input"));
    }
    auto banner = detail::parse_banner(line, src.line_no());
    if (!banner) {
        return std::unexpected(banner.error());
    }
    if (banner->format == detail::Format::array) {
        return std::unexpected(io::detail::make_error(IoError::unsupported_type, src.line_no(),
                                                      "array format: use read_dense()"));
    }
    const bool pattern = banner->field == detail::Field::pattern;
    const bool is_general = banner->symmetry == detail::Symmetry::general;
    const bool is_skew = banner->symmetry == detail::Symmetry::skew;

    if (!detail::next_data_line(src, line)) {
        return std::unexpected(make_error(IoError::unexpected_eof, src.line_no(), "missing size line"));
    }
    const auto size_tok = io::detail::split_ws(line);
    if (size_tok.size() != 3) {
        return std::unexpected(make_error(IoError::bad_header, src.line_no(),
                                          "size line must be 'rows cols nnz'"));
    }
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t nnz = 0;
    if (!parse_integer(size_tok[0], rows) || !parse_integer(size_tok[1], cols) ||
        !parse_integer(size_tok[2], nnz)) {
        return std::unexpected(make_error(IoError::bad_token, src.line_no(), std::string(line)));
    }
    if (rows > max_i || cols > max_i || nnz > max_i) {
        return std::unexpected(make_error(IoError::index_overflow, src.line_no(),
                                          "dimension or nnz does not fit the index type"));
    }

    const std::size_t fields_needed = pattern ? 2 : 3;
    // Reserve at most a bounded amount: the header is untrusted.
    std::vector<Triplet> entries;
    entries.reserve(std::min<std::size_t>(nnz, std::size_t{1} << 24));

    for (std::size_t k = 0; k < nnz; ++k) {
        if (!detail::next_data_line(src, line)) {
            return std::unexpected(make_error(IoError::unexpected_eof, src.line_no(),
                                              "expected " + std::to_string(nnz) + " entries, found " +
                                                  std::to_string(k)));
        }
        const auto tok = io::detail::split_ws(line);
        if (tok.size() != fields_needed) {
            return std::unexpected(make_error(IoError::bad_token, src.line_no(),
                                              "entry must have " + std::to_string(fields_needed) +
                                                  " fields"));
        }
        std::size_t i = 0;
        std::size_t j = 0;
        if (!parse_integer(tok[0], i) || !parse_integer(tok[1], j)) {
            return std::unexpected(make_error(IoError::bad_token, src.line_no(), std::string(line)));
        }
        if (i < 1 || i > rows || j < 1 || j > cols) {
            return std::unexpected(make_error(IoError::index_out_of_range, src.line_no(),
                                              std::string(line)));
        }
        T value = T{1};
        if (!pattern && !parse_value(tok[2], value)) {
            return std::unexpected(make_error(IoError::bad_token, src.line_no(), std::string(tok[2])));
        }
        const std::size_t r = i - 1;
        const std::size_t c = j - 1;

        if (!is_general) {
            if (r < c) {
                return std::unexpected(make_error(IoError::invalid_structure, src.line_no(),
                                                  "symmetric file stores the lower triangle only"));
            }
            if (is_skew && r == c) {
                if (value != T{0}) {
                    return std::unexpected(make_error(IoError::invalid_structure, src.line_no(),
                                                      "skew-symmetric matrix has a nonzero diagonal"));
                }
                continue; // a zero diagonal entry carries no information
            }
        }
        entries.push_back(Triplet{r, c, value});
        if (opts.expand_symmetric && !is_general && r != c) {
            entries.push_back(Triplet{c, r, is_skew ? -value : value});
        }
    }

    while (src.next(line)) {
        const auto t = io::detail::trim(line);
        if (!t.empty() && t.front() != '%') {
            return std::unexpected(make_error(IoError::count_mismatch, src.line_no(),
                                              "data after the declared nnz entries"));
        }
    }

    if (opts.reject_duplicates && entries.size() > 1) {
        auto sorted = entries;
        std::sort(sorted.begin(), sorted.end(), [](const Triplet& a, const Triplet& b) {
            return a.row != b.row ? a.row < b.row : a.col < b.col;
        });
        for (std::size_t k = 1; k < sorted.size(); ++k) {
            if (sorted[k].row == sorted[k - 1].row && sorted[k].col == sorted[k - 1].col) {
                return std::unexpected(make_error(IoError::invalid_structure, 0,
                                                  "duplicate entry at row " +
                                                      std::to_string(sorted[k].row + 1) + ", col " +
                                                      std::to_string(sorted[k].col + 1)));
            }
        }
    }

    auto matrix = Matrix::from_triplets(rows, cols, std::span<const Triplet>(entries));
    if (!matrix) {
        return std::unexpected(make_error(to_io_error(matrix.error()), 0, "matrix assembly failed"));
    }
    return std::move(*matrix);
}

template <typename T, typename I, numina::matrix::Major M>
[[nodiscard]] std::expected<numina::matrix::CompressedMatrix<T, I, M>, ParseError>
read(const std::filesystem::path& file, const ReadOptions& opts) {
    std::ifstream in(file);
    if (!in) {
        return std::unexpected(io::detail::make_error(IoError::open_failed, 0, file.string()));
    }
    return read<T, I, M>(in, opts);
}

template <typename T, typename I, numina::matrix::Major M>
[[nodiscard]] std::expected<void, IoError>
write(std::ostream& out, const numina::matrix::CompressedMatrix<T, I, M>& A) {
    constexpr bool by_row = M == numina::matrix::Major::row;
    const auto v = A.view();
    const std::size_t major_dim = by_row ? v.rows : v.cols;

    out << "%%MatrixMarket matrix coordinate " << (std::is_integral_v<T> ? "integer" : "real")
        << " general\n";
    out << v.rows << ' ' << v.cols << ' ' << v.nnz << '\n';
    for (std::size_t p = 0; p < major_dim; ++p) {
        const auto begin = static_cast<std::size_t>(v.major_ptr[p]);
        const auto end = static_cast<std::size_t>(v.major_ptr[p + 1]);
        for (std::size_t k = begin; k < end; ++k) {
            const auto minor = static_cast<std::size_t>(v.minor_idx[k]);
            const std::size_t r = by_row ? p : minor;
            const std::size_t c = by_row ? minor : p;
            out << (r + 1) << ' ' << (c + 1) << ' ';
            io::detail::write_value(out, v.values[k]);
            out << '\n';
        }
    }
    if (!out) {
        return std::unexpected(IoError::write_failed);
    }
    return {};
}

} // namespace numina::io::matrix_market

#endif // NUMINA_IO_MATRIX_MARKET_HPP
