# Starboard CTR — Reusable 3DS-on-Switch Runtime CMake Entrypoint
#
# Place at the root of `starboard-nx/starboard-ctr/CMakeLists.txt`.
# Thin per-game port repos (e.g. `starboard-nx/sm3dl-switch`) include this
# submodule via `add_subdirectory(deps/starboard-ctr)` and then call
# `starboard_ctr_configure_title(...)` to stamp their title identity, icon,
# Switch SD root, updater URL, and game-specific hook overrides.
#
# When built standalone (for runtime CI and C++ unit tests), this CMakeLists
# configures all shared runtime libraries and host test targets directly.

cmake_minimum_required(VERSION 3.26.0 FATAL_ERROR)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(StarboardCtr VERSION 0.1.0 LANGUAGES C CXX)
endif()

# ---------------------------------------------------------------------------
# Title parameterization (overridden by the parent per-game port repo)
# ---------------------------------------------------------------------------
set(STARBOARD_TITLE_NAME "Super Mario 3D Land" CACHE STRING
    "Display name shown in the Switch Homebrew Menu and desktop window")
set(STARBOARD_TITLE_SLUG "sm3dl" CACHE STRING
    "Short filesystem-safe title slug (used for default Switch SD folder and filenames)")
set(STARBOARD_SWITCH_ROOT_DIR "sdmc:/switch/${STARBOARD_TITLE_SLUG}" CACHE STRING
    "Switch SD card root directory for config/, logs/, game/, savedata/, shadercache/")
set(STARBOARD_SWITCH_NRO_AUTHOR "Starboard" CACHE STRING
    "Author string embedded in the Switch NACP")
set(STARBOARD_SWITCH_NRO_VERSION "0.1.0" CACHE STRING
    "Version string embedded in the Switch NACP (max 15 chars)")
set(STARBOARD_SWITCH_NRO_ICON "${CMAKE_CURRENT_SOURCE_DIR}/res/switch/icon.jpg" CACHE FILEPATH
    "256x256 JPEG icon embedded in the Switch NRO")
set(STARBOARD_SWITCH_UPDATE_MANIFEST_URL
    "https://github.com/starboard-nx/${STARBOARD_TITLE_SLUG}-switch/releases/latest/download/${STARBOARD_TITLE_SLUG}-switch-release.json"
    CACHE STRING
    "Default GitHub Releases manifest URL for the opt-in in-console Switch updater")
set(STARBOARD_RECOMP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../starboard-recomp" CACHE PATH
    "Path to the starboard-recomp Rust workspace (optional; auto-discovered for starboard-kit-tools)")

# Bridge Starboard-neutral cache variables into the existing runtime CMake
# variables so every existing target, prebuilt-runtime script, and host test
# compiles without breaking backwards compatibility.
if(NOT SM3DL_SWITCH_NRO_NAME)
    set(SM3DL_SWITCH_NRO_NAME "${STARBOARD_TITLE_NAME}" CACHE STRING "" FORCE)
endif()
if(NOT SM3DL_SWITCH_NRO_AUTHOR)
    set(SM3DL_SWITCH_NRO_AUTHOR "${STARBOARD_SWITCH_NRO_AUTHOR}" CACHE STRING "" FORCE)
endif()
if(NOT SM3DL_SWITCH_NRO_VERSION)
    set(SM3DL_SWITCH_NRO_VERSION "${STARBOARD_SWITCH_NRO_VERSION}" CACHE STRING "" FORCE)
endif()
if(NOT SM3DL_SWITCH_NRO_ICON)
    set(SM3DL_SWITCH_NRO_ICON "${STARBOARD_SWITCH_NRO_ICON}" CACHE FILEPATH "" FORCE)
endif()
if(NOT SM3DL_SWITCH_UPDATE_MANIFEST_URL)
    set(SM3DL_SWITCH_UPDATE_MANIFEST_URL "${STARBOARD_SWITCH_UPDATE_MANIFEST_URL}" CACHE STRING "" FORCE)
endif()

# Scope STARBOARD_SWITCH_ROOT_DIR to the few translation units that read it
# (early [[gnu::constructor]] / pre-hook config readers and the startup
# mismatch check) instead of passing it globally to every runtime and
# third-party file. Keeping shared libraries title-agnostic lets ccache share
# nearly all compiled Switch objects across per-game port repos.
set_property(SOURCE
    tools/sm3dl/native_game_runtime/sm3dl_native_game.cpp
    tools/sm3dl/native_game_runtime/sm3dl_switch_guard_alloc.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_window_frame.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_vulkan_plan.cpp
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_fragment_shader_gen.cpp
    tools/sm3dl/third_party/azahar_audio/audio_core/interpolate.cpp
    APPEND PROPERTY COMPILE_DEFINITIONS
        "STARBOARD_SWITCH_ROOT_DIR=\"${STARBOARD_SWITCH_ROOT_DIR}\"")

# Allow starboard-kit-tools discovery from an external starboard-recomp checkout.
if(EXISTS "${STARBOARD_RECOMP_DIR}/target/release/starboard-kit-tools" AND NOT SM3DL_KIT_TOOLS_BIN)
    set(SM3DL_KIT_TOOLS_BIN
        "${STARBOARD_RECOMP_DIR}/target/release/starboard-kit-tools"
        CACHE FILEPATH "" FORCE)
endif()

# Include the shared runtime sub-projects (exact modular structure from monorepo).
include("${CMAKE_CURRENT_SOURCE_DIR}/CMake/starboard_ctr_runtime.cmake")

# Helper macro for per-game repos that want to register custom title hooks
# or game-specific override translation units onto the Switch/desktop target.
function(starboard_ctr_add_title_sources)
    cmake_parse_arguments(ARG "" "HOOKS_HEADER;HOOKS_REGISTER" "SOURCES;INCLUDE_DIRS;DEFINITIONS" ${ARGN})
    if(TARGET sm3dl_native_game)
        if(ARG_SOURCES)
            target_sources(sm3dl_native_game PRIVATE ${ARG_SOURCES})
        endif()
        if(ARG_INCLUDE_DIRS)
            target_include_directories(sm3dl_native_game PRIVATE ${ARG_INCLUDE_DIRS})
        endif()
        if(ARG_DEFINITIONS)
            target_compile_definitions(sm3dl_native_game PRIVATE ${ARG_DEFINITIONS})
        endif()
        if(ARG_HOOKS_HEADER)
            target_compile_definitions(sm3dl_native_game PRIVATE
                "STARBOARD_CUSTOM_TITLE_HOOKS_HEADER=\"${ARG_HOOKS_HEADER}\"")
        endif()
        if(ARG_HOOKS_REGISTER)
            target_compile_definitions(sm3dl_native_game PRIVATE
                "STARBOARD_CUSTOM_TITLE_HOOKS_REGISTER=${ARG_HOOKS_REGISTER}")
        endif()
    endif()
endfunction()
