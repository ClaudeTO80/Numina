/**
 * @file io_error.hpp
 * @brief Error reporting for the Numina file readers and writers.
 *
 * Parse failures carry the 1-based line number where the problem was found,
 * so that a malformed file can be fixed without re-reading it by hand.
 */
#ifndef NUMINA_IO_IO_ERROR_HPP
#define NUMINA_IO_IO_ERROR_HPP

#include <cstddef>
#include <cstdint>
#include <string>

namespace numina::io {

/**
 * @brief Category of an I/O failure.
 */
enum class IoError : std::uint8_t {
    open_failed,            ///< The file or stream could not be opened.
    write_failed,           ///< The output stream reported an error.
    unexpected_eof,         ///< The input ended before the declared data.
    bad_header,             ///< Missing or malformed banner or header line.
    unsupported_type,       ///< Valid file, but a field or type this build does not read.
    bad_token,              ///< A token could not be parsed as the expected number.
    bad_format_descriptor,  ///< Harwell-Boeing Fortran format string not understood.
    index_out_of_range,     ///< A row or column index outside the declared dimensions.
    count_mismatch,         ///< Declared nnz or pointer count disagrees with the data.
    invalid_structure,      ///< The data does not form a valid compressed matrix.
    index_overflow,         ///< A dimension or index does not fit the index type I.
    out_of_memory           ///< The matrix could not be allocated.
};

/**
 * @brief A reader error with its location in the input.
 */
struct ParseError {
    IoError code;       ///< What went wrong.
    std::size_t line;   ///< 1-based line of the failure, 0 if not applicable.
    std::string detail; ///< Human-readable context (the offending token, etc.).
};

} // namespace numina::io

#endif // NUMINA_IO_IO_ERROR_HPP
