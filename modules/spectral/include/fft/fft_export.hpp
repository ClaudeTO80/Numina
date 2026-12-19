/**
 * @file fft_export.hpp
 * @brief Export macro FFT_API for the shared library build and static builds.
 */
#pragma once

#if defined(FFT_STATIC)
#  define FFT_API
#elif defined(_WIN32) || defined(__CYGWIN__)
#  if defined(FFT_BUILDING_LIBRARY)
#    define FFT_API __declspec(dllexport)
#  else
#    define FFT_API __declspec(dllimport)
#  endif
#else
#  if defined(FFT_BUILDING_LIBRARY)
#    define FFT_API __attribute__((visibility("default")))
#  else
/// @brief Export macro: expands to nothing for a static build, otherwise to the platform visibility attribute.
#    define FFT_API
#  endif
#endif
