/**
 * @file detail.hpp
 * @brief Shared helpers for the Matrix Market and Harwell-Boeing readers and writers.
 *
 * Not part of the public API: names live in numina::io::detail and may change.
 */
#ifndef NUMINA_IO_DETAIL_HPP
#define NUMINA_IO_DETAIL_HPP

#include "numina/error.hpp"
#include "numina/io/io_error.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <istream>
#include <limits>
#include <ostream>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <vector>

namespace numina::io::detail {

/// Trims spaces, tabs and carriage returns from both ends.
[[nodiscard]] inline std::string_view trim(std::string_view s) noexcept {
    const auto b = s.find_first_not_of(" \t\r");
    if (b == std::string_view::npos) {
        return {};
    }
    const auto e = s.find_last_not_of(" \t\r");
    return s.substr(b, e - b + 1);
}

/// Splits on runs of spaces or tabs.
[[nodiscard]] inline std::vector<std::string_view> split_ws(std::string_view s) {
    std::vector<std::string_view> out;
    std::size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r')) {
            ++i;
        }
        const std::size_t b = i;
        while (i < s.size() && s[i] != ' ' && s[i] != '\t' && s[i] != '\r') {
            ++i;
        }
        if (i > b) {
            out.push_back(s.substr(b, i - b));
        }
    }
    return out;
}

/// ASCII lower-case copy of a token.
[[nodiscard]] inline std::string lower(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

/**
 * @brief Line reader that counts lines for error reporting.
 */
class LineSource {
public:
    explicit LineSource(std::istream& in) noexcept : in_(in) {}

    /// Reads the next line into \p line. Returns false at end of input.
    bool next(std::string& line) {
        if (!std::getline(in_, line)) {
            return false;
        }
        ++line_no_;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        return true;
    }

    /// Number of lines read so far (1-based number of the last line).
    [[nodiscard]] std::size_t line_no() const noexcept { return line_no_; }

private:
    std::istream& in_;
    std::size_t line_no_ = 0;
};

/// Maps a storage-layer error to the I/O error vocabulary.
[[nodiscard]] inline IoError to_io_error(Error e) noexcept {
    switch (e) {
    case Error::index_overflow:
    case Error::blas_int_overflow:
        return IoError::index_overflow;
    case Error::index_out_of_range:
        return IoError::index_out_of_range;
    case Error::allocation_failed:
    case Error::size_overflow:
        return IoError::out_of_memory;
    default:
        return IoError::invalid_structure;
    }
}

/// Builds a ParseError.
[[nodiscard]] inline ParseError make_error(IoError code, std::size_t line, std::string detail) {
    return ParseError{code, line, std::move(detail)};
}

/// Parses a whole token as an integer of type U. Returns false on any failure.
template <typename U>
[[nodiscard]] bool parse_integer(std::string_view s, U& out) noexcept {
    s = trim(s);
    if (s.empty()) {
        return false;
    }
    if (s.front() == '+') {
        s.remove_prefix(1);
    }
    const char* last = s.data() + s.size();
    auto [p, ec] = std::from_chars(s.data(), last, out);
    return ec == std::errc{} && p == last;
}

/**
 * @brief Converts a Fortran real token to the form std::from_chars accepts.
 *
 * Accepts D exponents (1.0D+00), a missing exponent letter (1.0+05) and a
 * leading plus sign. The result is always a copy, so the input is untouched.
 */
[[nodiscard]] inline std::string normalize_real(std::string_view s) {
    s = trim(s);
    if (!s.empty() && s.front() == '+') {
        s.remove_prefix(1);
    }
    std::string out;
    out.reserve(s.size() + 1);
    for (char c : s) {
        out.push_back((c == 'd' || c == 'D') ? 'e' : c);
    }
    for (std::size_t k = 1; k < out.size(); ++k) {
        const char c = out[k];
        if ((c == '+' || c == '-') && out[k - 1] != 'e' && out[k - 1] != 'E') {
            out.insert(out.begin() + static_cast<std::ptrdiff_t>(k), 'e');
            break;
        }
    }
    return out;
}

/// Parses a whole token as a value of type U (integer or floating point).
template <typename U>
[[nodiscard]] bool parse_value(std::string_view s, U& out) {
    if constexpr (std::is_integral_v<U>) {
        return parse_integer(s, out);
    } else {
        const std::string norm = normalize_real(s);
        if (norm.empty()) {
            return false;
        }
        const char* last = norm.data() + norm.size();
        auto [p, ec] = std::from_chars(norm.data(), last, out);
        return ec == std::errc{} && p == last;
    }
}

/**
 * @brief Writes a value in the shortest form that reads back to the same value.
 *
 * Floating-point values use scientific notation with an uppercase E, which is
 * valid for both Matrix Market and the Fortran E descriptor.
 */
template <typename U>
void write_value(std::ostream& out, U value) {
    if constexpr (std::is_integral_v<U>) {
        out << value;
    } else {
        char buf[64];
        auto [p, ec] = std::to_chars(buf, buf + sizeof(buf), value, std::chars_format::scientific);
        std::string text(buf, p);
        for (char& c : text) {
            if (c == 'e') {
                c = 'E';
            }
        }
        out << text;
    }
}

/// Number of decimal digits in \p v (at least one).
[[nodiscard]] inline std::size_t digits(std::uint64_t v) noexcept {
    std::size_t d = 1;
    while (v >= 10) {
        v /= 10;
        ++d;
    }
    return d;
}

} // namespace numina::io::detail

#endif // NUMINA_IO_DETAIL_HPP
