/**
 * @file numinterp.hpp
 * @brief DEPRECATED compatibility header. Use <approxima/approxima.hpp>.
 *
 * The former NumInterp name is kept for one major series. It will be removed in a future
 * release. Define APPROXIMA_NO_LEGACY_WARNING to silence the message.
 */
#pragma once
#include <approxima/approxima.hpp>

#ifndef APPROXIMA_NO_LEGACY_WARNING
#pragma message("numinterp/ headers are deprecated: include <approxima/approxima.hpp> and use namespace numina::approxima. Define APPROXIMA_NO_LEGACY_WARNING to silence this message.")
#endif

namespace numinterp = numina::approxima;
