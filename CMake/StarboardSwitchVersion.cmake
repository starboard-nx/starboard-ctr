# StarboardSwitchVersion.cmake
#
# Shared one-line automatic `-dev.<5char_sha>` Switch NRO version helper.
#
# Usage in any per-game port CMakeLists.txt (right after `project(... VERSION x.y.z)`):
#
#   include("${CMAKE_CURRENT_SOURCE_DIR}/deps/starboard-ctr/CMake/StarboardSwitchVersion.cmake")
#
# Behavior:
#   - Auto-stamps `<PROJECT_VERSION>-dev.<5char_sha>` (guaranteed <= 15 chars
#     for the Nintendo Switch NACP display version field, valid SemVer ordering).
#   - Automatically refreshes the `-dev.<sha>` suffix on reconfigure after new
#     commits without touching explicit release overrides.
#   - If `-DSM3DL_SWITCH_NRO_VERSION=<ver>` is explicitly passed for a release
#     (e.g. `-DSM3DL_SWITCH_NRO_VERSION=0.4.3`), that value is preserved verbatim.
#   - Set `STARBOARD_SWITCH_VERSION_DEFINE_ONLY ON` before including if you only
#     want to load the helper functions and call `starboard_configure_switch_version()`
#     manually with custom arguments.

include_guard(GLOBAL)

function(starboard_compute_switch_dev_version out_var base_version git_sha)
    set(_base "${base_version}")
    if("${_base}" STREQUAL "")
        set(_base "0.1.0")
    endif()
    string(STRIP "${_base}" _base)

    set(_sha "${git_sha}")
    string(STRIP "${_sha}" _sha)
    string(TOLOWER "${_sha}" _sha)
    if("${_sha}" STREQUAL "")
        set(_sha "local")
    endif()

    set(_prefix "${_base}-dev.")
    string(LENGTH "${_prefix}" _prefix_len)
    if(_prefix_len GREATER 14)
        # Base version alone leaves no room for `-dev.<c>`; keep base <= 15 chars.
        string(SUBSTRING "${_base}" 0 15 _clamped)
        message(WARNING
            "StarboardSwitchVersion: base version '${_base}' is too long for '-dev.<hash>' "
            "within Switch NACP's 15-char limit; using '${_clamped}'")
        set(${out_var} "${_clamped}" PARENT_SCOPE)
        return()
    endif()

    math(EXPR _max_hash_len "15 - ${_prefix_len}")
    if(_max_hash_len GREATER 5)
        set(_max_hash_len 5)
    endif()
    string(LENGTH "${_sha}" _sha_len)
    if(_sha_len GREATER _max_hash_len)
        string(SUBSTRING "${_sha}" 0 ${_max_hash_len} _sha)
    endif()

    set(${out_var} "${_prefix}${_sha}" PARENT_SCOPE)
endfunction()

function(starboard_configure_switch_version)
    cmake_parse_arguments(ARG "" "BASE_VERSION;GIT_DIR;OUT_VAR" "" ${ARGN})

    # Respect an explicit non-auto override (e.g. -DSM3DL_SWITCH_NRO_VERSION=0.4.3
    # for release builds). If the cached value matches our own prior auto-stamp,
    # recompute it so new commits keep the -dev.<sha> suffix up to date.
    set(_explicit_override "")
    if(DEFINED SM3DL_SWITCH_NRO_VERSION AND NOT "${SM3DL_SWITCH_NRO_VERSION}" STREQUAL "")
        if(NOT DEFINED STARBOARD_SWITCH_VERSION_AUTO_STAMPED OR
           NOT "${SM3DL_SWITCH_NRO_VERSION}" STREQUAL "${STARBOARD_SWITCH_VERSION_AUTO_STAMPED}")
            set(_explicit_override "${SM3DL_SWITCH_NRO_VERSION}")
        endif()
    endif()

    if(NOT "${_explicit_override}" STREQUAL "")
        set(_resolved "${_explicit_override}")
        string(LENGTH "${_resolved}" _len)
        if(_len GREATER 15)
            message(FATAL_ERROR
                "StarboardSwitchVersion: SM3DL_SWITCH_NRO_VERSION='${_resolved}' exceeds "
                "Switch NACP's 15-character limit (${_len} chars)")
        endif()
        set(STARBOARD_SWITCH_NRO_VERSION "${_resolved}" CACHE STRING
            "Version string embedded in the Switch NACP (max 15 chars)" FORCE)
        set(SM3DL_SWITCH_NRO_VERSION "${_resolved}" CACHE STRING
            "Version string embedded in the Switch NACP (max 15 chars)" FORCE)
        unset(STARBOARD_SWITCH_VERSION_AUTO_STAMPED CACHE)
        if(ARG_OUT_VAR)
            set(${ARG_OUT_VAR} "${_resolved}" PARENT_SCOPE)
        endif()
        return()
    endif()

    set(_base "${ARG_BASE_VERSION}")
    if("${_base}" STREQUAL "")
        if(DEFINED PROJECT_VERSION AND NOT "${PROJECT_VERSION}" STREQUAL "")
            set(_base "${PROJECT_VERSION}")
        else()
            set(_base "0.1.0")
        endif()
    endif()

    set(_git_dir "${ARG_GIT_DIR}")
    if("${_git_dir}" STREQUAL "")
        set(_git_dir "${CMAKE_SOURCE_DIR}")
    endif()

    set(_sha "")
    find_program(_starboard_git_exe git)
    if(_starboard_git_exe)
        execute_process(
            COMMAND "${_starboard_git_exe}" -C "${_git_dir}" rev-parse --short=5 HEAD
            OUTPUT_VARIABLE _git_out
            RESULT_VARIABLE _git_rc
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(_git_rc EQUAL 0 AND NOT "${_git_out}" STREQUAL "")
            set(_sha "${_git_out}")
        endif()
    endif()

    starboard_compute_switch_dev_version(_resolved "${_base}" "${_sha}")
    set(STARBOARD_SWITCH_NRO_VERSION "${_resolved}" CACHE STRING
        "Version string embedded in the Switch NACP (max 15 chars)" FORCE)
    set(SM3DL_SWITCH_NRO_VERSION "${_resolved}" CACHE STRING
        "Version string embedded in the Switch NACP (max 15 chars)" FORCE)
    set(STARBOARD_SWITCH_VERSION_AUTO_STAMPED "${_resolved}" CACHE INTERNAL
        "Last version auto-stamped by StarboardSwitchVersion.cmake")

    if(ARG_OUT_VAR)
        set(${ARG_OUT_VAR} "${_resolved}" PARENT_SCOPE)
    endif()
endfunction()

if(NOT STARBOARD_SWITCH_VERSION_DEFINE_ONLY)
    starboard_configure_switch_version()
endif()
