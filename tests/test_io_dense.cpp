/**
 * @file test_io_dense.cpp
 * @brief Tests for the dense Matrix Market `array` reader and writer.
 *
 * Kept apart from test_io.cpp because DenseMatrix needs std::mdspan, which the
 * sparse tests do not.
 */
#include "numina/io/matrix_market.hpp"
#include "numina/io/matrix_market_dense.hpp"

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

using Dense = numina::matrix::DenseMatrix<double>;
using numina::io::IoError;

/// Row-major copy of a dense matrix, for comparisons.
std::vector<double> rowmajor(const Dense& m) {
    std::vector<double> out;
    for (std::size_t i = 0; i < m.rows(); ++i) {
        for (std::size_t j = 0; j < m.cols(); ++j) {
            out.push_back(m(i, j));
        }
    }
    return out;
}

template <typename R>
bool is_error_code(const R& r, IoError code) {
    return !r && r.error().code == code;
}

template <typename R>
bool is_error(const R& r, IoError code, std::size_t line) {
    return !r && r.error().code == code && r.error().line == line;
}

void test_general() {
    // Column-major values: col1 = (1,2), col2 = (3,4), col3 = (5,6) -> [1 3 5; 2 4 6].
    std::istringstream in(
        "%%MatrixMarket matrix array real general\n"
        "2 3\n1\n2\n3\n4\n5\n6\n");
    auto m = numina::io::matrix_market::read_dense<double>(in);
    CHECK(m.has_value());
    if (m) {
        CHECK(m->rows() == 2 && m->cols() == 3);
        CHECK(rowmajor(*m) == (std::vector<double>{1, 3, 5, 2, 4, 6}));
    }
}

void test_values_across_lines() {
    std::istringstream in(
        "%%MatrixMarket matrix array real general\n"
        "2 2\n% comment\n1 2 3\n\n4\n");
    auto m = numina::io::matrix_market::read_dense<double>(in);
    CHECK(m.has_value());
    if (m) {
        CHECK(rowmajor(*m) == (std::vector<double>{1, 3, 2, 4}));
    }
}

void test_symmetric() {
    // Lower triangle column-wise of [4 1 0; 1 5 2; 0 2 6]: 4,1,0 | 5,2 | 6.
    std::istringstream in(
        "%%MatrixMarket matrix array real symmetric\n"
        "3 3\n4\n1\n0\n5\n2\n6\n");
    auto m = numina::io::matrix_market::read_dense<double>(in);
    CHECK(m.has_value());
    if (m) {
        CHECK(rowmajor(*m) == (std::vector<double>{4, 1, 0, 1, 5, 2, 0, 2, 6}));
    }

    std::istringstream no_expand(
        "%%MatrixMarket matrix array real symmetric\n"
        "3 3\n4\n1\n0\n5\n2\n6\n");
    numina::io::matrix_market::DenseReadOptions opts;
    opts.expand_symmetric = false;
    auto stored = numina::io::matrix_market::read_dense<double>(no_expand, opts);
    CHECK(stored.has_value());
    if (stored) {
        CHECK(rowmajor(*stored) == (std::vector<double>{4, 0, 0, 1, 5, 0, 0, 2, 6}));
    }
}

void test_skew() {
    // Strictly lower triangle column-wise of [0 -1 2; 1 0 -3; -2 3 0]: 1,-2 | 3.
    std::istringstream in(
        "%%MatrixMarket matrix array real skew-symmetric\n"
        "3 3\n1\n-2\n3\n");
    auto m = numina::io::matrix_market::read_dense<double>(in);
    CHECK(m.has_value());
    if (m) {
        CHECK(rowmajor(*m) == (std::vector<double>{0, -1, 2, 1, 0, -3, -2, 3, 0}));
    }
}

void test_roundtrip() {
    std::mt19937_64 rng(99);
    std::uniform_real_distribution<double> val(-1e4, 1e4);
    Dense a;
    CHECK(a.resize(4, 5).has_value());
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 5; ++j) {
            a(i, j) = val(rng) * (j % 2 == 0 ? 1e-7 : 1.0);
        }
    }
    std::ostringstream out;
    CHECK(numina::io::matrix_market::write_dense(out, a).has_value());
    std::istringstream in(out.str());
    auto back = numina::io::matrix_market::read_dense<double>(in);
    CHECK(back.has_value());
    if (back) {
        CHECK(rowmajor(*back) == rowmajor(a));
    }
}

void test_errors() {
    auto read = [](const std::string& text) {
        std::istringstream in(text);
        return numina::io::matrix_market::read_dense<double>(in);
    };
    CHECK(is_error_code(read(""), IoError::unexpected_eof));
    CHECK(is_error_code(read("%%MatrixMarket matrix coordinate real general\n1 1 0\n"),
                        IoError::unsupported_type));
    CHECK(is_error_code(read("%%MatrixMarket matrix array pattern general\n1 1\n"),
                        IoError::bad_header));
    CHECK(is_error_code(read("%%MatrixMarket matrix array complex general\n1 1\n1 0\n"),
                        IoError::unsupported_type));
    CHECK(is_error_code(read("%%MatrixMarket matrix array real symmetric\n2 3\n1\n2\n3\n"),
                        IoError::invalid_structure));
    CHECK(is_error(read("%%MatrixMarket matrix array real general\n2 2\n1\n2\n3\nx\n"),
                   IoError::bad_token, 6));
    CHECK(is_error(read("%%MatrixMarket matrix array real general\n2 2\n1\n2\n"),
                   IoError::unexpected_eof, 4));
    CHECK(is_error(read("%%MatrixMarket matrix array real general\n2 2\n1\n2\n3\n4\n5\n"),
                   IoError::count_mismatch, 7));
    CHECK(is_error_code(read("%%MatrixMarket matrix array real general\n2 2\n1 2 3 4 5\n"),
                        IoError::count_mismatch));

    // The sparse reader refuses array files, and the dense reader refuses coordinate files.
    std::istringstream arr("%%MatrixMarket matrix array real general\n1 1\n1\n");
    CHECK(is_error_code(numina::io::matrix_market::read<double, std::int32_t,
                                                        numina::matrix::Major::row>(arr),
                        IoError::unsupported_type));
}

} // namespace

/// @brief Entry point: runs the dense matrix readers and writers test cases of this file.
int main() {
    test_general();
    test_values_across_lines();
    test_symmetric();
    test_skew();
    test_roundtrip();
    test_errors();

    if (g_failures == 0) {
        std::printf("test_io_dense: %d/%d checks passed\n", g_checks, g_checks);
        return 0;
    }
    std::fprintf(stderr, "test_io_dense: %d of %d checks failed\n", g_failures, g_checks);
    return 1;
}
