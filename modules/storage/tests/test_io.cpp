/**
 * @file test_io.cpp
 * @brief Tests for the Matrix Market and Harwell-Boeing readers and writers.
 *
 * Each case builds its input in memory, so no file is needed. Round trips are
 * exact: values are written in the shortest form that reads back identically.
 */
#include "numina/io/harwell_boeing.hpp"
#include "numina/io/matrix_market.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
int g_checks = 0;

/// @brief Records a failed check with its location; the test continues.
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                         #cond);                                                 \
        }                                                                        \
    } while (0)

using I = std::int32_t;
using Csr = numina::matrix::CompressedMatrix<double, I, numina::matrix::Major::row>;
using Csc = numina::matrix::CompressedMatrix<double, I, numina::matrix::Major::col>;
using Triplet = numina::matrix::Triplet<double>;
using numina::io::IoError;
using numina::io::ParseError;

/// Dense row-major copy of any compressed matrix, for comparisons.
template <typename M>
std::vector<double> dense(const M& m) {
    const auto v = m.view();
    std::vector<double> out(v.rows * v.cols, 0.0);
    const bool by_row = M::major == numina::matrix::Major::row;
    const std::size_t md = by_row ? v.rows : v.cols;
    for (std::size_t p = 0; p < md; ++p) {
        for (auto k = static_cast<std::size_t>(v.major_ptr[p]);
             k < static_cast<std::size_t>(v.major_ptr[p + 1]); ++k) {
            const auto minor = static_cast<std::size_t>(v.minor_idx[k]);
            const std::size_t r = by_row ? p : minor;
            const std::size_t c = by_row ? minor : p;
            out[r * v.cols + c] = v.values[k];
        }
    }
    return out;
}

/// Checks that a result is an error with the given code and line.
template <typename R>
bool is_error(const R& r, IoError code, std::size_t line) {
    return !r && r.error().code == code && r.error().line == line;
}

template <typename R>
bool is_error_code(const R& r, IoError code) {
    return !r && r.error().code == code;
}

std::vector<double> expected_dense(std::size_t rows, std::size_t cols,
                                   std::initializer_list<double> values) {
    std::vector<double> out(rows * cols, 0.0);
    std::size_t k = 0;
    for (double v : values) {
        out[k++] = v;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Matrix Market
// ---------------------------------------------------------------------------

void test_mm_roundtrip() {
    std::mt19937_64 rng(42);
    std::uniform_int_distribution<std::size_t> pick_r(0, 6);
    std::uniform_int_distribution<std::size_t> pick_c(0, 4);
    std::uniform_real_distribution<double> val(-1e3, 1e3);
    std::vector<Triplet> entries;
    for (int k = 0; k < 20; ++k) {
        entries.push_back(Triplet{pick_r(rng), pick_c(rng), val(rng)});
    }
    auto a = Csr::from_triplets(7, 5, entries);
    CHECK(a.has_value());
    if (!a) {
        return;
    }
    std::ostringstream out;
    CHECK(numina::io::matrix_market::write(out, *a).has_value());

    std::istringstream in(out.str());
    auto back = numina::io::matrix_market::read<double, I, numina::matrix::Major::row>(in);
    CHECK(back.has_value());
    if (back) {
        CHECK(dense(*back) == dense(*a));
        CHECK(back->nnz() == a->nnz());
    }

    // CSC input gives the same dense matrix.
    auto c = a->convert<numina::matrix::Major::col>();
    std::ostringstream out2;
    CHECK(numina::io::matrix_market::write(out2, c).has_value());
    std::istringstream in2(out2.str());
    auto back2 = numina::io::matrix_market::read<double, I, numina::matrix::Major::col>(in2);
    CHECK(back2.has_value());
    if (back2) {
        CHECK(dense(*back2) == dense(*a));
    }
}

void test_mm_symmetric_expand() {
    // Lower triangle of [4 1 0; 1 5 2; 0 2 6].
    std::istringstream in(
        "%%MatrixMarket matrix coordinate real symmetric\n"
        "% comment line\n"
        "3 3 5\n"
        "1 1 4\n2 1 1\n2 2 5\n3 2 2\n3 3 6\n");
    auto m = numina::io::matrix_market::read<double, I, numina::matrix::Major::row>(in);
    CHECK(m.has_value());
    if (m) {
        CHECK(m->nnz() == 7);
        CHECK(dense(*m) == expected_dense(3, 3, {4, 1, 0, 1, 5, 2, 0, 2, 6}));
    }
}

void test_mm_symmetric_no_expand() {
    std::istringstream in(
        "%%MatrixMarket matrix coordinate real symmetric\n"
        "3 3 2\n2 1 1\n3 3 6\n");
    numina::io::matrix_market::ReadOptions opts;
    opts.expand_symmetric = false;
    auto m = numina::io::matrix_market::read<double, I, numina::matrix::Major::row>(in, opts);
    CHECK(m.has_value());
    if (m) {
        CHECK(m->nnz() == 2);
        CHECK(dense(*m) == expected_dense(3, 3, {0, 0, 0, 1, 0, 0, 0, 0, 6}));
    }
}

void test_mm_skew() {
    std::istringstream in(
        "%%MatrixMarket matrix coordinate real skew-symmetric\n"
        "3 3 3\n2 1 1\n3 1 -2\n3 2 3\n");
    auto m = numina::io::matrix_market::read<double, I, numina::matrix::Major::row>(in);
    CHECK(m.has_value());
    if (m) {
        CHECK(dense(*m) == expected_dense(3, 3, {0, -1, 2, 1, 0, -3, -2, 3, 0}));
    }
}

void test_mm_pattern_and_integer() {
    std::istringstream pattern(
        "%%MatrixMarket matrix coordinate pattern general\n"
        "2 3 2\n1 3\n2 1\n");
    auto p = numina::io::matrix_market::read<double, I, numina::matrix::Major::col>(pattern);
    CHECK(p.has_value());
    if (p) {
        CHECK(dense(*p) == expected_dense(2, 3, {0, 0, 1, 1, 0, 0}));
    }

    std::istringstream integer(
        "%%MatrixMarket matrix coordinate integer general\n"
        "2 2 2\n1 1 7\n2 2 -3\n");
    auto q = numina::io::matrix_market::read<double, I, numina::matrix::Major::row>(integer);
    CHECK(q.has_value());
    if (q) {
        CHECK(dense(*q) == expected_dense(2, 2, {7, 0, 0, -3}));
    }
}

void test_mm_duplicates() {
    const char* text =
        "%%MatrixMarket matrix coordinate real general\n"
        "2 2 2\n1 1 1\n1 1 2\n";
    std::istringstream strict(text);
    auto r = numina::io::matrix_market::read<double, I, numina::matrix::Major::row>(strict);
    CHECK(is_error_code(r, IoError::invalid_structure));

    std::istringstream summed(text);
    numina::io::matrix_market::ReadOptions opts;
    opts.reject_duplicates = false;
    auto s = numina::io::matrix_market::read<double, I, numina::matrix::Major::row>(summed, opts);
    CHECK(s.has_value());
    if (s) {
        CHECK(dense(*s) == expected_dense(2, 2, {3, 0, 0, 0}));
    }
}

void test_mm_errors() {
    using R = numina::io::matrix_market::ReadOptions;
    auto read_csr = [](const std::string& text, const R& opts = {}) {
        std::istringstream in(text);
        return numina::io::matrix_market::read<double, I, numina::matrix::Major::row>(in, opts);
    };

    CHECK(is_error_code(read_csr(""), IoError::unexpected_eof));
    CHECK(is_error_code(read_csr("hello\n2 2 0\n"), IoError::bad_header));
    CHECK(is_error_code(read_csr("%%MatrixMarket matrix coordinate complex general\n1 1 0\n"),
                        IoError::unsupported_type));
    CHECK(is_error_code(read_csr("%%MatrixMarket matrix array real general\n1 1\n1\n"),
                        IoError::unsupported_type));
    CHECK(is_error_code(read_csr("%%MatrixMarket matrix coordinate real hermitian\n1 1 0\n"),
                        IoError::unsupported_type));
    CHECK(is_error_code(read_csr("%%MatrixMarket matrix coordinate pattern skew-symmetric\n1 1 0\n"),
                        IoError::bad_header));

    // Entry on line 4 (banner, size, first entry, second entry).
    CHECK(is_error(read_csr("%%MatrixMarket matrix coordinate real general\n"
                            "2 2 2\n1 1 1\n3 1 1\n"),
                   IoError::index_out_of_range, 4));
    CHECK(is_error(read_csr("%%MatrixMarket matrix coordinate real general\n"
                            "2 2 2\n1 1 1\n1 x 1\n"),
                   IoError::bad_token, 4));
    // EOF is reported at the last line read (line 3 here).
    CHECK(is_error(read_csr("%%MatrixMarket matrix coordinate real general\n"
                            "2 2 2\n1 1 1\n"),
                   IoError::unexpected_eof, 3));
    CHECK(is_error(read_csr("%%MatrixMarket matrix coordinate real general\n"
                            "2 2 1\n1 1 1\n2 2 2\n"),
                   IoError::count_mismatch, 4));
    CHECK(is_error_code(read_csr("%%MatrixMarket matrix coordinate real symmetric\n"
                                 "2 2 1\n1 2 5\n"),
                        IoError::invalid_structure));
    CHECK(is_error_code(read_csr("%%MatrixMarket matrix coordinate real skew-symmetric\n"
                                 "2 2 1\n1 1 5\n"),
                        IoError::invalid_structure));
}

void test_mm_write_format() {
    auto a = Csr::from_triplets(2, 2, std::vector<Triplet>{Triplet{0, 0, 1.5}, Triplet{1, 1, -2.0}});
    CHECK(a.has_value());
    if (a) {
        std::ostringstream out;
        CHECK(numina::io::matrix_market::write(out, *a).has_value());
        const std::string text = out.str();
        CHECK(text.rfind("%%MatrixMarket matrix coordinate real general\n2 2 2\n", 0) == 0);
        CHECK(text.find("1 1 1.5E+00\n") != std::string::npos);
        CHECK(text.find("2 2 -2E+00\n") != std::string::npos);
    }
}

// ---------------------------------------------------------------------------
// Harwell-Boeing
// ---------------------------------------------------------------------------

/// Header for a small RUA file. Counts and formats are supplied by the caller.
std::string hb_text(const std::string& mxtype, std::size_t nrow, std::size_t ncol, std::size_t nnz,
                    const std::string& body, const std::string& ptr_fmt = "(10I8)",
                    const std::string& ind_fmt = "(10I8)", const std::string& val_fmt = "(3E25.16)") {
    std::ostringstream s;
    s << "Test                                                                    TEST0001\n";
    s << "             4             1             1             2             0\n";
    s << mxtype << std::string(11, ' ');
    auto i14 = [&](std::size_t v) {
        std::string t = std::to_string(v);
        return std::string(14 - t.size(), ' ') + t;
    };
    s << i14(nrow) << i14(ncol) << i14(nnz) << i14(0) << "\n";
    auto pad = [](std::string t, std::size_t w) { return t + std::string(w - t.size(), ' '); };
    s << pad(ptr_fmt, 16) << pad(ind_fmt, 16) << pad(val_fmt, 20) << pad("", 20) << "\n";
    s << body;
    return s.str();
}

void test_hb_read_unsymmetric() {
    // The 3x3 example: col1 {1}, col2 {2}, col3 {1,3} -> [1 0 3; 0 2 0; 0 0 0.4].
    const std::string body =
        "       1       2       3       5\n"
        "       1       2       1       3\n"
        "  1.0000000000000000D+00  2.0000000000000000E+00  3.0000000000000000+00\n"
        "  4.0000000000000000-01\n";
    std::istringstream in(hb_text("RUA", 3, 3, 4, body));
    auto m = numina::io::harwell_boeing::read<double, I>(in);
    CHECK(m.has_value());
    if (m) {
        CHECK(dense(*m) == expected_dense(3, 3, {1, 0, 3, 0, 2, 0, 0, 0, 0.4}));
    }
}

void test_hb_read_symmetric_and_skew() {
    // Lower triangle of [4 1 0; 1 5 2; 0 2 6]: col1 {1,2}, col2 {2,3}, col3 {3}.
    const std::string sym_body =
        "       1       3       5       6\n"
        "       1       2       2       3       3\n"
        "  4.0000000000000000E+00  1.0000000000000000E+00  5.0000000000000000E+00\n"
        "  2.0000000000000000E+00  6.0000000000000000E+00\n";
    std::istringstream sym(hb_text("RSA", 3, 3, 5, sym_body));
    auto s = numina::io::harwell_boeing::read<double, I>(sym);
    CHECK(s.has_value());
    if (s) {
        CHECK(dense(*s) == expected_dense(3, 3, {4, 1, 0, 1, 5, 2, 0, 2, 6}));
    }

    // Skew: lower triangle with 1 at (2,1), -2 at (3,1), 3 at (3,2).
    const std::string skew_body =
        "       1       3       4       4\n"
        "       2       3       3\n"
        "  1.0000000000000000E+00 -2.0000000000000000E+00  3.0000000000000000E+00\n";
    std::istringstream skew(hb_text("RZA", 3, 3, 3, skew_body));
    auto z = numina::io::harwell_boeing::read<double, I>(skew);
    CHECK(z.has_value());
    if (z) {
        CHECK(dense(*z) == expected_dense(3, 3, {0, -1, 2, 1, 0, -3, -2, 3, 0}));
    }
}

void test_hb_roundtrip() {
    std::mt19937_64 rng(7);
    std::uniform_int_distribution<std::size_t> pick(0, 5);
    std::uniform_real_distribution<double> val(-1e-3, 1e6);
    std::vector<Triplet> entries;
    for (int k = 0; k < 15; ++k) {
        entries.push_back(Triplet{pick(rng), pick(rng), val(rng)});
    }
    auto a = Csc::from_triplets(6, 6, entries);
    CHECK(a.has_value());
    if (!a) {
        return;
    }
    std::ostringstream out;
    CHECK(numina::io::harwell_boeing::write(out, *a).has_value());
    std::istringstream in(out.str());
    auto back = numina::io::harwell_boeing::read<double, I>(in);
    CHECK(back.has_value());
    if (back) {
        CHECK(dense(*back) == dense(*a));
    }

    // Symmetric write keeps the lower triangle and reads back as the symmetric matrix.
    std::vector<Triplet> sym;
    for (const Triplet& t : entries) {
        sym.push_back(t);
        if (t.row != t.col) {
            sym.push_back(Triplet{t.col, t.row, t.value});
        }
    }
    auto s = Csc::from_triplets(6, 6, sym);
    CHECK(s.has_value());
    if (s) {
        numina::io::harwell_boeing::WriteOptions wo;
        wo.symmetric = true;
        std::ostringstream sout;
        CHECK(numina::io::harwell_boeing::write(sout, *s, wo).has_value());
        std::istringstream sin(sout.str());
        auto sback = numina::io::harwell_boeing::read<double, I>(sin);
        CHECK(sback.has_value());
        if (sback) {
            // Same dense matrix only where the input was symmetric, which sym is by construction.
            CHECK(dense(*sback) == dense(*s));
        }
    }
}

void test_hb_errors() {
    auto read_text = [](const std::string& text) {
        std::istringstream in(text);
        return numina::io::harwell_boeing::read<double, I>(in);
    };
    const std::string ok_body =
        "       1       2       3       5\n"
        "       1       2       1       3\n"
        "  1.0000000000000000E+00  2.0000000000000000E+00  3.0000000000000000E+00\n"
        "  4.0000000000000000E-01\n";

    CHECK(is_error_code(read_text(""), IoError::unexpected_eof));
    CHECK(is_error_code(read_text(hb_text("CUA", 3, 3, 4, ok_body)), IoError::unsupported_type));
    CHECK(is_error_code(read_text(hb_text("PUA", 3, 3, 4, ok_body)), IoError::unsupported_type));
    CHECK(is_error_code(read_text(hb_text("RUE", 3, 3, 4, ok_body)), IoError::unsupported_type));
    CHECK(is_error_code(read_text(hb_text("RUA", 3, 3, 4, ok_body, "(1P5I8)")),
                        IoError::bad_format_descriptor));
    CHECK(is_error_code(read_text(hb_text("RUA", 3, 3, 4, ok_body, "(10I8)", "(10I8)", "(3X,E25.16)")),
                        IoError::bad_format_descriptor));
    // Truncated: only two of the four values present.
    CHECK(is_error_code(read_text(hb_text("RUA", 3, 3, 4,
                                          "       1       2       3       5\n"
                                          "       1       2       1       3\n"
                                          "  1.0000000000000000E+00  2.0000000000000000E+00\n")),
                        IoError::bad_token));
    // Pointer of zero is not valid in a 1-based file.
    CHECK(is_error_code(read_text(hb_text("RUA", 3, 3, 4,
                                          "       0       2       3       5\n"
                                          "       1       2       1       3\n"
                                          "  1.0000000000000000E+00  2.0000000000000000E+00  3.0000000000000000E+00\n"
                                          "  4.0000000000000000E-01\n")),
                        IoError::invalid_structure));
    // Row index beyond nrow: caught by validation.
    CHECK(is_error_code(read_text(hb_text("RUA", 3, 3, 4,
                                          "       1       2       3       5\n"
                                          "       1       2       1       4\n"
                                          "  1.0000000000000000E+00  2.0000000000000000E+00  3.0000000000000000E+00\n"
                                          "  4.0000000000000000E-01\n")),
                        IoError::index_out_of_range));
    // Symmetric file with an upper-triangle entry.
    // Entry (1,2) in column 2 is in the upper triangle: pointers 1 1 2, row index 1.
    CHECK(is_error_code(read_text(hb_text("RSA", 2, 2, 1,
                                          "       1       1       2\n"
                                          "       1\n"
                                          "  1.0000000000000000E+00\n")),
                        IoError::invalid_structure));
}

void test_hb_format_parsing() {
    using numina::io::harwell_boeing::detail::parse_format;
    auto a = parse_format("(5E16.8)");
    CHECK(a.has_value() && a->kind == 'E' && a->count == 5 && a->width == 16);
    auto b = parse_format("(I8)");
    CHECK(b.has_value() && b->kind == 'I' && b->count == 1 && b->width == 8);
    auto c = parse_format("(3D25.16)");
    CHECK(c.has_value() && c->kind == 'D' && c->count == 3 && c->width == 25);
    CHECK(!parse_format("(3(1X,I5))"));
    CHECK(!parse_format("(1P5E16.8)"));
    CHECK(!parse_format("(0I8)"));
    CHECK(!parse_format("10I8"));
}

// ---------------------------------------------------------------------------
// from_compressed (storage-side constructor used by the HB reader)
// ---------------------------------------------------------------------------

void test_from_compressed() {
    std::vector<I> ptr{0, 1, 2};
    std::vector<I> idx{0, 1};
    std::vector<double> val{5.0, 6.0};
    auto ok = Csc::from_compressed(2, 2, ptr, idx, val);
    CHECK(ok.has_value());
    if (ok) {
        CHECK(dense(*ok) == expected_dense(2, 2, {5, 0, 0, 6}));
    }

    std::vector<I> bad_ptr{0, 1};
    CHECK(!Csc::from_compressed(2, 2, bad_ptr, idx, val));
    std::vector<I> unsorted_idx{1, 0};
    std::vector<I> ptr2{0, 2, 2};
    CHECK(!Csc::from_compressed(2, 2, ptr2, unsorted_idx, val));
    std::vector<I> oob_idx{0, 5};
    CHECK(!Csc::from_compressed(2, 2, ptr, oob_idx, val));
}

} // namespace

/// @brief Entry point: runs the sparse matrix readers and writers test cases of this file.
int main() {
    test_mm_roundtrip();
    test_mm_symmetric_expand();
    test_mm_symmetric_no_expand();
    test_mm_skew();
    test_mm_pattern_and_integer();
    test_mm_duplicates();
    test_mm_errors();
    test_mm_write_format();
    test_hb_read_unsymmetric();
    test_hb_read_symmetric_and_skew();
    test_hb_roundtrip();
    test_hb_errors();
    test_hb_format_parsing();
    test_from_compressed();

    if (g_failures == 0) {
        std::printf("test_io: %d/%d checks passed\n", g_checks, g_checks);
        return 0;
    }
    std::fprintf(stderr, "test_io: %d of %d checks failed\n", g_failures, g_checks);
    return 1;
}
