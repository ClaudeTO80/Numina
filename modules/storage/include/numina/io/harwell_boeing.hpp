/**
 * @file harwell_boeing.hpp
 * @brief Read and write sparse matrices in the Harwell-Boeing (compressed column) format.
 *
 * Supported: assembled real matrices, MXTYPE `RUA` (unsymmetric), `RSA`
 * (symmetric) and `RZA` (skew-symmetric). Right-hand sides are not read: the
 * reader stops after the matrix data. Fixed-width Fortran descriptors `Iw`,
 * `Ew.d`, `Dw.d` and `Fw.d`, with an optional repeat count, are parsed.
 *
 * Harwell-Boeing is always compressed by column, so the reader returns a CSC
 * matrix and the writer accepts only CSC. Convert a CSR matrix first with
 * convert<Major::col>().
 *
 * Symmetric types store the lower triangle (row >= col). A stored entry in the
 * upper triangle is an error.
 *
 * Indices and pointers are 1-based in the file and 0-based in memory.
 *
 * The module is header-only, like the rest of Numina.
 */
#ifndef NUMINA_IO_HARWELL_BOEING_HPP
#define NUMINA_IO_HARWELL_BOEING_HPP

#include "numina/io/detail.hpp"
#include "numina/io/io_error.hpp"
#include "numina/sparse_matrix.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <istream>
#include <limits>
#include <ostream>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace numina::io::harwell_boeing {

/**
 * @brief Options for reading.
 */
struct ReadOptions {
    /// For symmetric types, expand the stored lower triangle to the full matrix.
    /// If false, the result is the stored triangle, not the full matrix.
    bool expand_symmetric = true;
};

/**
 * @brief Options for writing.
 */
struct WriteOptions {
    /// Write MXTYPE RSA with the lower triangle only. Requires a square matrix.
    /// The caller must guarantee symmetry: the upper triangle is discarded.
    bool symmetric = false;
    /// Title, at most 72 characters. Longer titles are truncated.
    std::string title = "numina";
    /// Key, at most 8 characters. Longer keys are truncated.
    std::string key = "NUMINA";
};

namespace detail {

/// One Fortran edit descriptor of the form r Iw, Ew.d, Dw.d or Fw.d.
struct FortranFormat {
    char kind;          ///< One of 'I', 'E', 'D', 'F'.
    std::size_t count;  ///< Fields per line.
    std::size_t width;  ///< Characters per field.
};

/// Reads an unsigned decimal number with a bounded number of digits.
[[nodiscard]] inline bool read_bounded_uint(std::string_view s, std::size_t& pos,
                                            std::size_t& out) noexcept {
    const std::size_t start = pos;
    out = 0;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        if (out > 100000) {
            return false;
        }
        out = out * 10 + static_cast<std::size_t>(s[pos] - '0');
        ++pos;
    }
    return pos > start;
}

/// Parses "(rXw)", "(rXw.d)" or "(Xw)" with X in I, E, D, F.
[[nodiscard]] inline std::expected<FortranFormat, IoError> parse_format(std::string_view text) {
    const std::string_view f = io::detail::trim(text);
    if (f.size() < 3 || f.front() != '(' || f.back() != ')') {
        return std::unexpected(IoError::bad_format_descriptor);
    }
    const std::string_view body = f.substr(1, f.size() - 2);
    std::size_t pos = 0;
    std::size_t count = 1;
    if (pos < body.size() && body[pos] >= '0' && body[pos] <= '9' &&
        !read_bounded_uint(body, pos, count)) {
        return std::unexpected(IoError::bad_format_descriptor);
    }
    if (pos >= body.size()) {
        return std::unexpected(IoError::bad_format_descriptor);
    }
    const char kind = static_cast<char>(std::toupper(static_cast<unsigned char>(body[pos])));
    ++pos;
    if (kind != 'I' && kind != 'E' && kind != 'D' && kind != 'F') {
        return std::unexpected(IoError::bad_format_descriptor);
    }
    std::size_t width = 0;
    if (!read_bounded_uint(body, pos, width)) {
        return std::unexpected(IoError::bad_format_descriptor);
    }
    if (pos < body.size() && body[pos] == '.') {
        ++pos;
        std::size_t decimals = 0;
        if (!read_bounded_uint(body, pos, decimals)) {
            return std::unexpected(IoError::bad_format_descriptor);
        }
    }
    if (pos != body.size() || count == 0 || width == 0 || width > 200 || count > 1000) {
        return std::unexpected(IoError::bad_format_descriptor);
    }
    return FortranFormat{kind, count, width};
}

/// Substring at [pos, pos + w) of a header line, empty if the line is shorter.
[[nodiscard]] inline std::string_view field(const std::string& line, std::size_t pos,
                                            std::size_t w) noexcept {
    if (pos >= line.size()) {
        return {};
    }
    return std::string_view(line).substr(pos, w);
}

/**
 * @brief Reads n values laid out in fixed-width fields, several per line.
 */
template <typename U>
[[nodiscard]] std::expected<void, ParseError>
read_block(io::detail::LineSource& src, std::size_t n, const FortranFormat& fmt,
           std::vector<U>& out) {
    using io::detail::make_error;
    constexpr std::size_t reserve_cap = std::size_t{1} << 24; // untrusted header: bounded reserve
    out.reserve(std::min(n, reserve_cap));
    std::string line;
    std::size_t remaining = n;
    while (remaining > 0) {
        if (!src.next(line)) {
            return std::unexpected(make_error(IoError::unexpected_eof, src.line_no(),
                                              "data block ended with " + std::to_string(remaining) +
                                                  " values missing"));
        }
        const std::size_t take = std::min(remaining, fmt.count);
        for (std::size_t k = 0; k < take; ++k) {
            const std::string_view text = field(line, k * fmt.width, fmt.width);
            U value{};
            if (!io::detail::parse_value(text, value)) {
                return std::unexpected(make_error(IoError::bad_token, src.line_no(),
                                                  std::string(io::detail::trim(text))));
            }
            out.push_back(value);
        }
        remaining -= take;
    }
    return {};
}

/// Right-justifies \p text in a field of \p width characters.
[[nodiscard]] inline std::string right(std::string text, std::size_t width) {
    if (text.size() < width) {
        text.insert(0, width - text.size(), ' ');
    }
    return text;
}

/// Left-justifies \p text in a field of \p width characters.
[[nodiscard]] inline std::string left(std::string text, std::size_t width) {
    if (text.size() < width) {
        text.append(width - text.size(), ' ');
    }
    return text;
}

/// Ceiling division for line counts.
[[nodiscard]] constexpr std::size_t ceil_div(std::size_t a, std::size_t b) noexcept {
    return (a + b - 1) / b;
}

} // namespace detail

/**
 * @brief Reads a Harwell-Boeing stream. The result is always built in CSC.
 */
template <typename T, typename I>
[[nodiscard]] std::expected<numina::matrix::CompressedMatrix<T, I, numina::matrix::Major::col>, ParseError>
read(std::istream& in, const ReadOptions& opts = {});

/**
 * @brief Reads a Harwell-Boeing file.
 */
template <typename T, typename I>
[[nodiscard]] std::expected<numina::matrix::CompressedMatrix<T, I, numina::matrix::Major::col>, ParseError>
read(const std::filesystem::path& file, const ReadOptions& opts = {});

/**
 * @brief Writes a CSC matrix in Harwell-Boeing form (RUA, or RSA if requested).
 *
 * Values are written with the E25.16 descriptor, in the shortest form that
 * reads back to the same value. Requires a floating-point value type.
 */
template <typename T, typename I>
[[nodiscard]] std::expected<void, IoError>
write(std::ostream& out, const numina::matrix::CompressedMatrix<T, I, numina::matrix::Major::col>& A,
      const WriteOptions& opts = {});

// ---------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------

template <typename T, typename I>
[[nodiscard]] std::expected<numina::matrix::CompressedMatrix<T, I, numina::matrix::Major::col>, ParseError>
read(std::istream& in, const ReadOptions& opts) {
    using Matrix = numina::matrix::CompressedMatrix<T, I, numina::matrix::Major::col>;
    using Triplet = numina::matrix::Triplet<T>;
    using io::detail::make_error;
    using io::detail::parse_integer;
    using io::detail::to_io_error;

    constexpr auto max_i = static_cast<std::size_t>(std::numeric_limits<I>::max());

    io::detail::LineSource src(in);
    std::string l1;
    std::string l2;
    std::string l3;
    std::string l4;
    for (std::string* l : {&l1, &l2, &l3, &l4}) {
        if (!src.next(*l)) {
            return std::unexpected(make_error(IoError::unexpected_eof, src.line_no(),
                                              "header line missing"));
        }
    }

    // Line 2: TOTCRD PTRCRD INDCRD VALCRD RHSCRD, five I14 fields.
    std::size_t rhscrd = 0;
    if (!parse_integer(detail::field(l2, 56, 14), rhscrd)) {
        return std::unexpected(make_error(IoError::bad_header, 2, "RHSCRD is not an integer"));
    }

    // Line 3: MXTYPE (A3), 11 blanks, then NROW NCOL NNZERO NELTVL as I14.
    const std::string mxtype = io::detail::lower(io::detail::trim(detail::field(l3, 0, 3)));
    std::size_t nrow = 0;
    std::size_t ncol = 0;
    std::size_t nnz = 0;
    if (!parse_integer(detail::field(l3, 14, 14), nrow) ||
        !parse_integer(detail::field(l3, 28, 14), ncol) ||
        !parse_integer(detail::field(l3, 42, 14), nnz)) {
        return std::unexpected(make_error(IoError::bad_header, 3, "dimensions are not integers"));
    }

    // Line 4: PTRFMT (A16), INDFMT (A16), VALFMT (A20), RHSFMT (A20).
    const auto ptr_text = detail::field(l4, 0, 16);
    const auto ind_text = detail::field(l4, 16, 16);
    const auto val_text = detail::field(l4, 32, 20);

    if (mxtype.size() != 3 || mxtype[0] != 'r' || mxtype[2] != 'a') {
        return std::unexpected(make_error(IoError::unsupported_type, 3,
                                          "MXTYPE '" + mxtype + "': only real assembled matrices"));
    }
    const char sym = mxtype[1];
    if (sym != 'u' && sym != 's' && sym != 'z') {
        return std::unexpected(make_error(IoError::unsupported_type, 3,
                                          "MXTYPE '" + mxtype + "': only RUA, RSA and RZA"));
    }
    if (nrow > max_i || ncol > max_i || nnz > max_i) {
        return std::unexpected(make_error(IoError::index_overflow, 3,
                                          "dimension or nnz does not fit the index type"));
    }

    if (rhscrd > 0) {
        std::string skipped;
        if (!src.next(skipped)) {
            return std::unexpected(make_error(IoError::unexpected_eof, src.line_no(),
                                              "right-hand side header line missing"));
        }
    }

    auto ptr_fmt = detail::parse_format(ptr_text);
    auto ind_fmt = detail::parse_format(ind_text);
    auto val_fmt = detail::parse_format(val_text);
    if (!ptr_fmt || !ind_fmt || !val_fmt) {
        return std::unexpected(make_error(IoError::bad_format_descriptor, 4, "cannot parse formats"));
    }
    if (ptr_fmt->kind != 'I' || ind_fmt->kind != 'I') {
        return std::unexpected(make_error(IoError::bad_format_descriptor, 4,
                                          "pointer and index formats must be integer (I)"));
    }
    if (std::is_integral_v<T> ? val_fmt->kind != 'I' : val_fmt->kind == 'I') {
        return std::unexpected(make_error(IoError::bad_format_descriptor, 4,
                                          "value format does not match the value type"));
    }

    // Pointers and indices, read as I. Values are checked after the conversion to 0-based.
    std::vector<I> ptr;
    std::vector<I> ind;
    std::vector<T> vals;
    if (auto r = detail::read_block<I>(src, ncol + 1, *ptr_fmt, ptr); !r) {
        return std::unexpected(r.error());
    }
    if (auto r = detail::read_block<I>(src, nnz, *ind_fmt, ind); !r) {
        return std::unexpected(r.error());
    }
    if (auto r = detail::read_block<T>(src, nnz, *val_fmt, vals); !r) {
        return std::unexpected(r.error());
    }

    // File is 1-based: shift to 0-based. Reject values below 1 before subtracting.
    for (I& p : ptr) {
        if (p < I{1}) {
            return std::unexpected(make_error(IoError::invalid_structure, 0, "pointer below 1"));
        }
        p = static_cast<I>(p - I{1});
    }
    for (I& r : ind) {
        if (r < I{1}) {
            return std::unexpected(make_error(IoError::index_out_of_range, 0, "row index below 1"));
        }
        r = static_cast<I>(r - I{1});
    }

    if (sym == 'u') {
        auto m = Matrix::from_compressed(nrow, ncol, std::span<const I>(ptr), std::span<const I>(ind),
                                         std::span<const T>(vals));
        if (!m) {
            return std::unexpected(make_error(to_io_error(m.error()), 0, "invalid pattern"));
        }
        return std::move(*m);
    }

    // Symmetric (s) or skew-symmetric (z): the stored entries are the lower triangle.
    if (nrow != ncol) {
        return std::unexpected(make_error(IoError::invalid_structure, 3,
                                          "symmetric matrix must be square"));
    }
    const bool skew = sym == 'z';
    if (!opts.expand_symmetric) {
        for (std::size_t j = 0; j < ncol; ++j) {
            for (auto k = static_cast<std::size_t>(ptr[j]); k < static_cast<std::size_t>(ptr[j + 1]); ++k) {
                if (static_cast<std::size_t>(ind[k]) < j) {
                    return std::unexpected(make_error(IoError::invalid_structure, 0,
                                                      "symmetric file stores the lower triangle only"));
                }
            }
        }
        auto m = Matrix::from_compressed(nrow, ncol, std::span<const I>(ptr), std::span<const I>(ind),
                                         std::span<const T>(vals));
        if (!m) {
            return std::unexpected(make_error(to_io_error(m.error()), 0, "invalid pattern"));
        }
        return std::move(*m);
    }

    std::vector<Triplet> entries;
    entries.reserve(std::min<std::size_t>(2 * nnz, std::size_t{1} << 24));
    for (std::size_t j = 0; j < ncol; ++j) {
        for (auto k = static_cast<std::size_t>(ptr[j]); k < static_cast<std::size_t>(ptr[j + 1]); ++k) {
            const auto i = static_cast<std::size_t>(ind[k]);
            const T v = vals[k];
            if (i < j) {
                return std::unexpected(make_error(IoError::invalid_structure, 0,
                                                  "symmetric file stores the lower triangle only"));
            }
            if (skew && i == j) {
                if (v != T{0}) {
                    return std::unexpected(make_error(IoError::invalid_structure, 0,
                                                      "skew-symmetric matrix has a nonzero diagonal"));
                }
                continue;
            }
            entries.push_back(Triplet{i, j, v});
            if (i != j) {
                entries.push_back(Triplet{j, i, skew ? -v : v});
            }
        }
    }
    auto m = Matrix::from_triplets(nrow, ncol, std::span<const Triplet>(entries));
    if (!m) {
        return std::unexpected(make_error(to_io_error(m.error()), 0, "matrix assembly failed"));
    }
    return std::move(*m);
}

template <typename T, typename I>
[[nodiscard]] std::expected<numina::matrix::CompressedMatrix<T, I, numina::matrix::Major::col>, ParseError>
read(const std::filesystem::path& file, const ReadOptions& opts) {
    std::ifstream in(file);
    if (!in) {
        return std::unexpected(io::detail::make_error(IoError::open_failed, 0, file.string()));
    }
    return read<T, I>(in, opts);
}

template <typename T, typename I>
[[nodiscard]] std::expected<void, IoError>
write(std::ostream& out, const numina::matrix::CompressedMatrix<T, I, numina::matrix::Major::col>& A,
      const WriteOptions& opts) {
    static_assert(std::is_floating_point_v<T>, "Harwell-Boeing writer requires a floating-point type");

    const auto v = A.view();
    const std::size_t nrow = v.rows;
    const std::size_t ncol = v.cols;
    if (opts.symmetric && nrow != ncol) {
        return std::unexpected(IoError::invalid_structure);
    }

    // Collect the entries to write, in column order. Symmetric: lower triangle only.
    std::vector<std::size_t> ptr1(ncol + 1, 1); // 1-based pointers
    std::vector<std::size_t> ind1;
    std::vector<T> vals;
    ind1.reserve(v.nnz);
    vals.reserve(v.nnz);
    for (std::size_t j = 0; j < ncol; ++j) {
        const auto begin = static_cast<std::size_t>(v.major_ptr[j]);
        const auto end = static_cast<std::size_t>(v.major_ptr[j + 1]);
        for (std::size_t k = begin; k < end; ++k) {
            const auto i = static_cast<std::size_t>(v.minor_idx[k]);
            if (opts.symmetric && i < j) {
                continue;
            }
            ind1.push_back(i + 1);
            vals.push_back(v.values[k]);
        }
        ptr1[j + 1] = ind1.size() + 1;
    }
    const std::size_t nnz = ind1.size();

    // Integer fields: wide enough for the largest value, at most 80 columns per line.
    const std::size_t largest = std::max({nrow, ncol, nnz + 1});
    const std::size_t w = io::detail::digits(largest) + 1;
    const std::size_t per_line = 80 / w;
    constexpr std::size_t value_width = 25; // E25.16
    constexpr std::size_t values_per_line = 3;

    const std::size_t ptrcrd = detail::ceil_div(ncol + 1, per_line);
    const std::size_t indcrd = detail::ceil_div(nnz, per_line);
    const std::size_t valcrd = detail::ceil_div(nnz, values_per_line);
    const std::size_t totcrd = ptrcrd + indcrd + valcrd;

    // Line 1: title (A72) and key (A8).
    out << detail::left(opts.title.substr(0, 72), 72) << detail::left(opts.key.substr(0, 8), 8) << '\n';
    // Line 2: TOTCRD PTRCRD INDCRD VALCRD RHSCRD as I14.
    out << detail::right(std::to_string(totcrd), 14) << detail::right(std::to_string(ptrcrd), 14)
        << detail::right(std::to_string(indcrd), 14) << detail::right(std::to_string(valcrd), 14)
        << detail::right("0", 14) << '\n';
    // Line 3: MXTYPE, 11 blanks, NROW NCOL NNZERO NELTVL as I14.
    out << (opts.symmetric ? "RSA" : "RUA") << std::string(11, ' ')
        << detail::right(std::to_string(nrow), 14) << detail::right(std::to_string(ncol), 14)
        << detail::right(std::to_string(nnz), 14) << detail::right("0", 14) << '\n';
    // Line 4: formats.
    const std::string int_fmt = "(" + std::to_string(per_line) + "I" + std::to_string(w) + ")";
    out << detail::left(int_fmt, 16) << detail::left(int_fmt, 16) << detail::left("(3E25.16)", 20)
        << detail::left("", 20) << '\n';

    auto emit_ints = [&](const std::vector<std::size_t>& data) {
        for (std::size_t k = 0; k < data.size(); ++k) {
            out << detail::right(std::to_string(data[k]), w);
            if ((k + 1) % per_line == 0 || k + 1 == data.size()) {
                out << '\n';
            }
        }
    };
    emit_ints(ptr1);
    emit_ints(ind1);

    for (std::size_t k = 0; k < nnz; ++k) {
        std::ostringstream text;
        io::detail::write_value(text, vals[k]);
        out << detail::right(text.str(), value_width);
        if ((k + 1) % values_per_line == 0 || k + 1 == nnz) {
            out << '\n';
        }
    }
    if (!out) {
        return std::unexpected(IoError::write_failed);
    }
    return {};
}

} // namespace numina::io::harwell_boeing

#endif // NUMINA_IO_HARWELL_BOEING_HPP
