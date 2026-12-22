# NuminaExprTk.cmake
#
# Shared ExprTk setup for every Numina module. ExprTk is a third-party,
# header-only expression parser (MIT), pinned in 3rdParty/versions.txt and fetched
# to the root 3rdParty/exprtk by scripts/fetch-3rdparty.sh.
#
# Include it from any module that needs text expressions. It defines:
#   - the option NUMINA_EXPRTK (default OFF, so the default build has no dependency);
#   - the interface target Numina::exprtk, whose headers are SYSTEM includes so that
#     warnings inside ExprTk do not reach -Werror. Only created when the option is on.
#
# Every module that includes this file sees the same target, so the path lives here
# and nowhere else.

include_guard(GLOBAL)

option(NUMINA_EXPRTK "Use ExprTk (3rdParty/exprtk) for text expressions in the modules that support them" OFF)

set(NUMINA_EXPRTK_DIR "${CMAKE_CURRENT_LIST_DIR}/../3rdParty/exprtk")

if(NUMINA_EXPRTK AND NOT TARGET Numina::exprtk)
    if(NOT EXISTS "${NUMINA_EXPRTK_DIR}/exprtk.hpp")
        message(FATAL_ERROR "ExprTk not found in 3rdParty/exprtk. Run scripts/fetch-3rdparty.sh from the repository root")
    endif()
    add_library(numina_exprtk INTERFACE)
    add_library(Numina::exprtk ALIAS numina_exprtk)
    target_include_directories(numina_exprtk SYSTEM INTERFACE "${NUMINA_EXPRTK_DIR}")
endif()
