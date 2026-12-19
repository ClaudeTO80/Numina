/**
 * @file fft.hpp
 * @brief Umbrella header: includes the whole public API of the spectrum module.
 */
#pragma once

// Basic API: numina::spectrum::forward, numina::spectrum::inverse.
#include "simple.hpp"

// Filtering: low-pass, high-pass, band-pass and band-stop of real signals.
#include "filter.hpp"
#include "frequency.hpp"
#include "stream_filter.hpp"

// Advanced API: explicit plans, normalization, algorithm selection, workspaces.
#include "exceptions.hpp"
#include "fft_plan.hpp"
#include "nd_plan.hpp"
#include "real_nd_plan.hpp"
#include "real_plan.hpp"
#include "shape.hpp"
#include "types.hpp"
#include "version.hpp"
#include "workspace.hpp"
