# Standalone host-native Switch deko3d shader pack CLI (starboard-shader-pack).
#
# Builds with zero SDL/OpenGL/Vulkan/libzip/Switch dependencies on Linux,
# macOS (arm64 / x86_64), and Windows (MinGW-w64) in a few seconds, linking
# host libuam.a produced by tools/sm3dl/uam/build-uam-host.sh.
cmake_minimum_required(VERSION 3.24.0 FATAL_ERROR)
if(APPLE AND NOT DEFINED CMAKE_OSX_DEPLOYMENT_TARGET AND NOT DEFINED ENV{MACOSX_DEPLOYMENT_TARGET})
    # Apple libc++ enables floating-point std::to_chars starting in macOS 13.3.
    set(CMAKE_OSX_DEPLOYMENT_TARGET "13.3" CACHE STRING "Minimum macOS deployment target")
endif()
project(StarboardShaderPackCli LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(STARBOARD_CTR_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

set(SM3DL_HOST_UAM_DIR "" CACHE PATH "Directory containing include/uam_api.h and lib/libuam.a")
if(NOT SM3DL_HOST_UAM_DIR)
    message(FATAL_ERROR "SM3DL_HOST_UAM_DIR must point to the host UAM output directory (include/uam_api.h + lib/libuam.a)")
endif()

find_library(HOST_UAM_LIBRARY NAMES uam PATHS "${SM3DL_HOST_UAM_DIR}/lib" NO_DEFAULT_PATH REQUIRED)
find_path(HOST_UAM_INCLUDE_DIR NAMES uam_api.h PATHS "${SM3DL_HOST_UAM_DIR}/include" NO_DEFAULT_PATH REQUIRED)

# Header-only spdlog (only spdlog/fmt/fmt.h is used by glsl_shader_decompiler.cpp).
set(SPDLOG_INCLUDE_DIR "" CACHE PATH "Optional path to spdlog/include directory")
if(NOT SPDLOG_INCLUDE_DIR)
    set(_spdlog_rev "27cb4c76708608465c413f6d0e6b8d99a4d84302")
    set(_spdlog_dir "${CMAKE_BINARY_DIR}/_spdlog")
    set(_spdlog_inc "${_spdlog_dir}/spdlog-${_spdlog_rev}/include")
    if(NOT EXISTS "${_spdlog_inc}/spdlog/fmt/fmt.h")
        set(_spdlog_tgz "${_spdlog_dir}/spdlog.tar.gz")
        file(MAKE_DIRECTORY "${_spdlog_dir}")
        file(DOWNLOAD
            "https://github.com/gabime/spdlog/archive/${_spdlog_rev}.tar.gz"
            "${_spdlog_tgz}"
            TLS_VERIFY ON
            STATUS _spdlog_dl_status
        )
        list(GET _spdlog_dl_status 0 _spdlog_dl_code)
        if(NOT _spdlog_dl_code EQUAL 0)
            list(GET _spdlog_dl_status 1 _spdlog_dl_msg)
            message(FATAL_ERROR "Failed to download spdlog headers: ${_spdlog_dl_msg}")
        endif()
        file(ARCHIVE_EXTRACT INPUT "${_spdlog_tgz}" DESTINATION "${_spdlog_dir}")
    endif()
    set(SPDLOG_INCLUDE_DIR "${_spdlog_inc}")
endif()

# Compute SM3DL_UAM_IDENTITY identically to runtime/three_ds_recomp/src/CMakeLists.txt
# so PC-generated shader packs match the Switch NRO's stamp byte-for-byte.
set(_sm3dl_uam_inputs
    "${STARBOARD_CTR_ROOT}/tools/sm3dl/uam/fetch-uam.sh"
    "${STARBOARD_CTR_ROOT}/tools/sm3dl/uam/uam-switch-library.patch")
set(_sm3dl_uam_text "")
foreach(_sm3dl_uam_input IN LISTS _sm3dl_uam_inputs)
    file(READ "${_sm3dl_uam_input}" _sm3dl_uam_part)
    # Normalize CRLF -> LF so Windows git checkouts match the Linux Switch NRO identity.
    string(REPLACE "\r\n" "\n" _sm3dl_uam_part "${_sm3dl_uam_part}")
    string(APPEND _sm3dl_uam_text "${_sm3dl_uam_part}")
endforeach()
string(SHA256 SM3DL_UAM_INPUTS_SHA256 "${_sm3dl_uam_text}")
string(SUBSTRING "${SM3DL_UAM_INPUTS_SHA256}" 0 16 SM3DL_UAM_IDENTITY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_sm3dl_uam_inputs})
message(STATUS "starboard-shader-pack: UAM identity ${SM3DL_UAM_IDENTITY}")

add_executable(starboard-shader-pack
    "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp"
    "${STARBOARD_CTR_ROOT}/tools/sm3dl/native_game_runtime/sm3dl_switch_shader_precompile.cpp"
    "${STARBOARD_CTR_ROOT}/tools/sm3dl/native_pica_frontend/sm3dl_native_pica_draw_state.cpp"
    "${STARBOARD_CTR_ROOT}/tools/sm3dl/native_pica_frontend/sm3dl_native_pica_fragment_lighting_gen.cpp"
    "${STARBOARD_CTR_ROOT}/tools/sm3dl/native_pica_frontend/sm3dl_native_pica_fragment_shader_gen.cpp"
    "${STARBOARD_CTR_ROOT}/tools/sm3dl/native_pica_frontend/sm3dl_native_pica_proctex.cpp"
    "${STARBOARD_CTR_ROOT}/tools/sm3dl/native_pica_frontend/sm3dl_native_pica_program_descriptor.cpp"
    "${STARBOARD_CTR_ROOT}/tools/sm3dl/native_pica_frontend/sm3dl_native_pica_shader_gen.cpp"
    "${STARBOARD_CTR_ROOT}/tools/sm3dl/third_party/azahar_pica/video_core/shader/generator/glsl_shader_decompiler.cpp"
    "${STARBOARD_CTR_ROOT}/runtime/three_ds_recomp/src/fast/renderer3ds/pica_gl_shader_dialect.cpp"
    "${STARBOARD_CTR_ROOT}/runtime/three_ds_recomp/src/fast/renderer3ds/pica_tev_program.cpp"
    "${STARBOARD_CTR_ROOT}/runtime/three_ds_recomp/src/fast/sm3dl/pica_fragment_lighting.cpp"
)

target_include_directories(starboard-shader-pack PRIVATE
    "${STARBOARD_CTR_ROOT}/tools/sm3dl/native_game_runtime"
    "${STARBOARD_CTR_ROOT}/tools/sm3dl/native_pica_frontend"
    "${STARBOARD_CTR_ROOT}/tools/sm3dl/third_party/azahar_pica"
    "${STARBOARD_CTR_ROOT}/runtime/three_ds_recomp/include"
    "${HOST_UAM_INCLUDE_DIR}"
    "${SPDLOG_INCLUDE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/compat"
)

target_compile_definitions(starboard-shader-pack PRIVATE
    SPDLOG_HEADER_ONLY
    FMT_CONSTEVAL=
    "SM3DL_UAM_IDENTITY=\"${SM3DL_UAM_IDENTITY}\""
    STARBOARD_SHADER_PACK_CLI=1
)

find_package(Threads REQUIRED)
target_link_libraries(starboard-shader-pack PRIVATE "${HOST_UAM_LIBRARY}" Threads::Threads)

if(NOT MSVC)
    target_compile_options(starboard-shader-pack PRIVATE
        -O2 -w
        "-ffile-prefix-map=${STARBOARD_CTR_ROOT}=starboard-ctr"
        "-ffile-prefix-map=${CMAKE_BINARY_DIR}=build"
        "-ffile-prefix-map=${SPDLOG_INCLUDE_DIR}=spdlog"
    )
endif()

# Mesa/UAM's GLSL recursive parser needs >= 4 MiB stack; Windows defaults to 1 MiB.
if(MINGW)
    target_link_options(starboard-shader-pack PRIVATE
        -static -static-libgcc -static-libstdc++ -Wl,--stack,8388608)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(starboard-shader-pack PRIVATE
        -static-libgcc -static-libstdc++)
elseif(APPLE)
    target_link_options(starboard-shader-pack PRIVATE
        -Wl,-stack_size,0x800000)
endif()
