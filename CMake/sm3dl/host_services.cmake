# CTR host services: the full and PICA-only service hosts, the PICA client bridge, the title AOT stub and
# game module, the A32 process, savestate and boot probe, and their tests.
# Included from the root CMakeLists.txt, in its scope.

# Replacement system data archives (shared font, Mii, countries, NG word)
# from Citra/Azahar: the .romfs files in third_party/ctr_open_source_archives
# become arrays in the build (README.md and licenses in that folder).
set(_ctr_open_source_archives_dir
    ${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/third_party/ctr_open_source_archives)
set(_ctr_open_source_archives_names shared_font mii country_list bad_word_list)
set(_ctr_open_source_archives_inputs)
foreach(_name IN LISTS _ctr_open_source_archives_names)
    list(APPEND _ctr_open_source_archives_inputs
        ${_ctr_open_source_archives_dir}/data/${_name}.romfs)
endforeach()
string(REPLACE ";" "," _ctr_open_source_archives_names_arg
    "${_ctr_open_source_archives_names}")
set(_ctr_open_source_archives_cpp
    ${CMAKE_CURRENT_BINARY_DIR}/generated/ctr_open_source_archives_data.cpp)
add_custom_command(
    OUTPUT ${_ctr_open_source_archives_cpp}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/generated
    COMMAND ${CMAKE_COMMAND}
        -DOUTPUT=${_ctr_open_source_archives_cpp}
        -DDATA_DIR=${_ctr_open_source_archives_dir}/data
        -DNAMES=${_ctr_open_source_archives_names_arg}
        -P ${_ctr_open_source_archives_dir}/embed_romfs.cmake
    DEPENDS ${_ctr_open_source_archives_inputs}
        ${_ctr_open_source_archives_dir}/embed_romfs.cmake
    COMMENT "Embedding the replacement system archives (shared font, Mii...)"
    VERBATIM)
# A single producer of the .cpp for the two libraries below (VS/Make generators).
add_custom_target(ctr_open_source_archives_data DEPENDS ${_ctr_open_source_archives_cpp})

# MIT Texture2DDecoder (BC4/BC5/BC7 + ASTC4x4) for runtime Switch MiiModel decoding.
add_library(sm3dl_texture2ddecoder STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/third_party/texture2ddecoder/bcn.cpp
    tools/sm3dl/third_party/texture2ddecoder/astc.cpp
)
target_include_directories(sm3dl_texture2ddecoder PUBLIC
    tools/sm3dl/third_party/texture2ddecoder
)
sm3dl_target_defaults(sm3dl_texture2ddecoder NO_WARNING_OVERRIDE FOLDER Tools)

set(_sm3dl_native_a32_ctr_host_sources
    tools/sm3dl/native_game_runtime/ctr_aes_ccm.cpp
    tools/sm3dl/native_game_runtime/ctr_layered_romfs.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_ctr_system_archives.cpp
    ${_ctr_open_source_archives_cpp}
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_ctr_host.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_ctr_host_system.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_ctr_host_applet.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_ctr_host_directory.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_ctr_host_hid.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_ctr_host_gsp.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_ctr_host_dsp.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_ctr_host_fs.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_ctr_save_safety.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_ctr_host_state.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_ctr_host_time.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_guest_state_dump.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_dsp_hle.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_dsp_memory_adapter.cpp
    tools/sm3dl/native_game_runtime/starboard_hd_rumble.cpp
    tools/sm3dl/native_game_runtime/starboard_mii_bridge.cpp
    tools/sm3dl/native_game_runtime/starboard_mii_model_renderer.cpp
    tools/sm3dl/third_party/azahar_audio/audio_core/codec.cpp
    tools/sm3dl/third_party/azahar_audio/audio_core/interpolate.cpp
    tools/sm3dl/third_party/azahar_audio/audio_core/hle/filter.cpp
    tools/sm3dl/third_party/azahar_audio/audio_core/hle/mixers.cpp
    tools/sm3dl/third_party/azahar_audio/audio_core/hle/source.cpp
)
add_library(sm3dl_native_a32_ctr_host STATIC EXCLUDE_FROM_ALL
    ${_sm3dl_native_a32_ctr_host_sources})
target_include_directories(sm3dl_native_a32_ctr_host PUBLIC
    tools/sm3dl/native_game_runtime
)
target_include_directories(sm3dl_native_a32_ctr_host PRIVATE
    tools/sm3dl/third_party/azahar_audio
)
target_link_libraries(sm3dl_native_a32_ctr_host PUBLIC
    nlohmann_json::nlohmann_json
    sm3dl_sha256
    three_ds_recomp_input
    sm3dl_native_a32_process
    sm3dl_native_pica_frontend
    sm3dl_native_pica_transfer)
target_link_libraries(sm3dl_native_a32_ctr_host PRIVATE
    sm3dl_texture2ddecoder)
sm3dl_target_defaults(sm3dl_native_a32_ctr_host FOLDER Tools)

add_executable(sm3dl_native_audio_storage_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_audio_storage_tests.cpp)
target_include_directories(sm3dl_native_audio_storage_tests PRIVATE
    tools/sm3dl/third_party/azahar_audio)
target_link_libraries(sm3dl_native_audio_storage_tests PRIVATE
    sm3dl_native_a32_ctr_host)
sm3dl_target_defaults(sm3dl_native_audio_storage_tests NO_WARNING_OVERRIDE FOLDER Tests)

# config/audio_interpolation: original-mode bit identity, cubic/sinc stepping identity, signal
# quality and (with --bench) the cost of 24 voices.
add_executable(sm3dl_native_audio_interpolation_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_audio_interpolation_tests.cpp)
target_include_directories(sm3dl_native_audio_interpolation_tests PRIVATE
    tools/sm3dl/third_party/azahar_audio)
target_link_libraries(sm3dl_native_audio_interpolation_tests PRIVATE
    sm3dl_native_a32_ctr_host)
sm3dl_target_defaults(sm3dl_native_audio_interpolation_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Whole DSP mix (24 sources, mixers, aux, savestates) bit-identical to the pre-optimization code;
# --bench times an SM3DL-like frame. AArch64 with the Switch flags under qemu:
# tools/sm3dl/native_game_runtime/run_audio_dsp_mix_tests_qemu.sh.
add_executable(sm3dl_native_audio_dsp_mix_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_audio_dsp_mix_tests.cpp)
target_include_directories(sm3dl_native_audio_dsp_mix_tests PRIVATE
    tools/sm3dl/third_party/azahar_audio)
target_link_libraries(sm3dl_native_audio_dsp_mix_tests PRIVATE
    sm3dl_native_a32_ctr_host)
sm3dl_target_defaults(sm3dl_native_audio_dsp_mix_tests NO_WARNING_OVERRIDE FOLDER Tests)

# B31: sample-for-sample equivalence tests against the reference mixer functions and --bench.
add_executable(sm3dl_native_audio_mix_equivalence_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_audio_mix_equivalence_tests.cpp)
target_include_directories(sm3dl_native_audio_mix_equivalence_tests PRIVATE
    tools/sm3dl/third_party/azahar_audio)
target_link_libraries(sm3dl_native_audio_mix_equivalence_tests PRIVATE
    sm3dl_native_a32_ctr_host)
sm3dl_target_defaults(sm3dl_native_audio_mix_equivalence_tests NO_WARNING_OVERRIDE FOLDER Tests)

add_executable(starboard_hd_rumble_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/starboard_hd_rumble_tests.cpp)
target_link_libraries(starboard_hd_rumble_tests PRIVATE
    sm3dl_native_a32_ctr_host)
sm3dl_target_defaults(starboard_hd_rumble_tests NO_WARNING_OVERRIDE FOLDER Tests)

add_executable(starboard_mii_bridge_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/starboard_mii_bridge_tests.cpp)
target_link_libraries(starboard_mii_bridge_tests PRIVATE
    sm3dl_native_a32_ctr_host)
sm3dl_target_defaults(starboard_mii_bridge_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Private title modules retain the exact CTR/SVC implementation but may only
# reach graphics through the stable host-service ABI. This variant therefore
# has no direct renderer dependency or callable PICA frontend path.
add_library(sm3dl_native_a32_ctr_service_host STATIC EXCLUDE_FROM_ALL
    ${_sm3dl_native_a32_ctr_host_sources})
target_include_directories(sm3dl_native_a32_ctr_service_host PUBLIC
    tools/sm3dl/native_game_runtime)
target_include_directories(sm3dl_native_a32_ctr_service_host PRIVATE
    tools/sm3dl/third_party/azahar_audio)
target_link_libraries(sm3dl_native_a32_ctr_service_host PUBLIC
    nlohmann_json::nlohmann_json
    sm3dl_sha256
    three_ds_recomp_input
    sm3dl_native_a32_process
    sm3dl_native_pica_transfer)
target_link_libraries(sm3dl_native_a32_ctr_service_host PRIVATE
    sm3dl_texture2ddecoder)
target_compile_definitions(sm3dl_native_a32_ctr_service_host PRIVATE
    SM3DL_CTR_HOST_SERVICE_PICA_ONLY=1)
target_compile_options(sm3dl_native_a32_ctr_service_host PRIVATE
    "${WARNING_OVERRIDE}")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    target_compile_definitions(sm3dl_native_a32_ctr_service_host PRIVATE
        NOMINMAX)
    set_property(TARGET sm3dl_native_a32_ctr_service_host PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_property(TARGET sm3dl_native_a32_ctr_service_host PROPERTY FOLDER Tools)
add_dependencies(sm3dl_native_a32_ctr_host ctr_open_source_archives_data)
add_dependencies(sm3dl_native_a32_ctr_service_host ctr_open_source_archives_data)

add_library(sm3dl_pica_client_bridge STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_pica_client_bridge.cpp
)
target_include_directories(sm3dl_pica_client_bridge PUBLIC
    tools/sm3dl/native_game_runtime
)
target_link_libraries(sm3dl_pica_client_bridge PUBLIC
    sm3dl_module)
target_compile_options(sm3dl_pica_client_bridge PRIVATE
    "${WARNING_OVERRIDE}")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    target_compile_definitions(sm3dl_pica_client_bridge PRIVATE
        NOMINMAX)
    set_property(TARGET sm3dl_pica_client_bridge PROPERTY
        MSVC_RUNTIME_LIBRARY
        "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_property(TARGET sm3dl_pica_client_bridge PROPERTY FOLDER Tools)

if (SM3DL_DIRECT_AOT_PLUGIN)
    if (CMAKE_SYSTEM_NAME STREQUAL "NintendoSwitch")
        add_library(sm3dl_title_aot_stub STATIC EXCLUDE_FROM_ALL
            tools/sm3dl/native_game_runtime/sm3dl_title_aot_stub.cpp)
    else()
        add_library(sm3dl_title_aot_stub SHARED EXCLUDE_FROM_ALL
            tools/sm3dl/native_game_runtime/sm3dl_title_aot_stub.cpp)
    endif()
    target_include_directories(sm3dl_title_aot_stub PRIVATE
        tools/sm3dl/native_game_runtime
        tools/sm3dl/native_a32_runtime
        ${SM3DL_PINNED_A32_ROOT})
    target_compile_options(sm3dl_title_aot_stub PRIVATE
        "${WARNING_OVERRIDE}")
    set_target_properties(sm3dl_title_aot_stub PROPERTIES
        PREFIX ""
        OUTPUT_NAME "sm3dl_title_aot")
    if(ANDROID)
        set_target_properties(sm3dl_title_aot_stub PROPERTIES
            PREFIX "lib" OUTPUT_NAME "sm3dl_title_bootstrap")
    endif()
    if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
        target_compile_definitions(sm3dl_title_aot_stub PRIVATE NOMINMAX)
        set_property(TARGET sm3dl_title_aot_stub PROPERTY
            MSVC_RUNTIME_LIBRARY
            "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    endif()
    set_property(TARGET sm3dl_title_aot_stub PROPERTY FOLDER Tools)
endif()

if (SM3DL_WHOLE_AOT_PRODUCT_MODE AND
    (TARGET sm3dl_native_whole_aot OR SM3DL_DIRECT_AOT_PLUGIN) AND
    NOT CMAKE_SYSTEM_NAME STREQUAL "NintendoSwitch")
    add_library(sm3dl_game_module SHARED EXCLUDE_FROM_ALL
        tools/sm3dl/native_game_module/sm3dl_game_module_runtime.cpp
        tools/sm3dl/native_game_module/sm3dl_game_module_ui_profile.cpp
        tools/sm3dl/native_game_module/sm3dl_game_module_exports.cpp
        tools/sm3dl/native_game_runtime/sm3dl_ctr_filesystem_client_bridge.cpp)
    target_include_directories(sm3dl_game_module PRIVATE
        tools/sm3dl/native_game_module
        tools/sm3dl/native_game_runtime)
    target_link_libraries(sm3dl_game_module PRIVATE
        sm3dl_native_a32_process_image
        sm3dl_native_a32_ctr_service_host
        sm3dl_pica_client_bridge
        sm3dl_module
        nlohmann_json::nlohmann_json)
    if (SM3DL_DIRECT_AOT_PLUGIN)
        target_link_libraries(sm3dl_game_module PRIVATE
            sm3dl_title_aot_stub)
    endif()
    target_compile_options(sm3dl_game_module PRIVATE "${WARNING_OVERRIDE}")
    set_target_properties(sm3dl_game_module PROPERTIES
        PREFIX ""
        OUTPUT_NAME "sm3dl_game_module")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        # Packaged as forge/sm3dl_game_module.so beside the package root's
        # sm3dl_title_aot.so: never record the publisher's build
        # directory as a library search path.
        set_target_properties(sm3dl_game_module PROPERTIES
            BUILD_RPATH_USE_ORIGIN TRUE
            BUILD_RPATH "$ORIGIN;$ORIGIN/..;$ORIGIN/../lib"
            INSTALL_RPATH "$ORIGIN;$ORIGIN/..;$ORIGIN/../lib")
    endif()
    sm3dl_target_defaults(sm3dl_game_module NO_WARNING_OVERRIDE FOLDER Tools)

    add_executable(sm3dl_game_module_smoke EXCLUDE_FROM_ALL
        tools/sm3dl/native_game_module/sm3dl_game_module_smoke.cpp)
    target_link_libraries(sm3dl_game_module_smoke PRIVATE
        sm3dl_module
        sm3dl_forge_content_filesystem)
    add_dependencies(sm3dl_game_module_smoke sm3dl_game_module)
    target_compile_options(sm3dl_game_module_smoke PRIVATE
        "${WARNING_OVERRIDE}")
    sm3dl_target_defaults(sm3dl_game_module_smoke NO_WARNING_OVERRIDE FOLDER Tests)
endif()

add_executable(sm3dl_pica_client_bridge_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_pica_client_bridge_tests.cpp
)
target_link_libraries(sm3dl_pica_client_bridge_tests PRIVATE
    sm3dl_pica_client_bridge)
target_compile_options(sm3dl_pica_client_bridge_tests PRIVATE
    "${WARNING_OVERRIDE}")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    target_compile_definitions(sm3dl_pica_client_bridge_tests PRIVATE
        NOMINMAX)
    set_property(TARGET sm3dl_pica_client_bridge_tests PROPERTY
        MSVC_RUNTIME_LIBRARY
        "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_property(TARGET sm3dl_pica_client_bridge_tests PROPERTY
    FOLDER Tests)

add_executable(sm3dl_native_a32_process_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_process_tests.cpp
)
target_link_libraries(sm3dl_native_a32_process_tests PRIVATE
    sm3dl_native_a32_process)
if (TARGET sm3dl_native_a32_aot)
    target_link_libraries(sm3dl_native_a32_process_tests PRIVATE
        sm3dl_native_a32_aot)
    target_compile_definitions(sm3dl_native_a32_process_tests PRIVATE
        SM3DL_NATIVE_A32_AOT_TESTS=1)
endif()
if (TARGET sm3dl_native_whole_aot)
    target_compile_definitions(sm3dl_native_a32_process_tests PRIVATE
        SM3DL_NATIVE_WHOLE_AOT_TESTS=1)
endif()
if (SM3DL_WHOLE_AOT_PRODUCT_MODE)
    # The process library dispatches whole-AOT product blocks, which have no
    # interpreter native-function entries (NativeA32Process::Run).
    target_compile_definitions(sm3dl_native_a32_process_tests PRIVATE
        SM3DL_NATIVE_A32_PRODUCT_DISPATCH_TESTS=1)
endif()
sm3dl_target_defaults(sm3dl_native_a32_process_tests FOLDER Tests)

add_executable(sm3dl_whole_aot_asm_helpers_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_whole_aot_asm_helpers.cpp
    tools/sm3dl/native_game_runtime/sm3dl_whole_aot_asm_helpers_tests.cpp
)
target_include_directories(sm3dl_whole_aot_asm_helpers_tests PRIVATE
    tools/sm3dl/native_game_runtime
    tools/sm3dl/native_a32_runtime
)
target_link_libraries(sm3dl_whole_aot_asm_helpers_tests PRIVATE
    sm3dl_native_a32_process_core
)
sm3dl_target_defaults(sm3dl_whole_aot_asm_helpers_tests FOLDER Tests)

# Exercise DispatchWholeAotProduct (SM3DL_WHOLE_AOT_PRODUCT_MODE=1) meeting
# external functions that are RVCT library natives (__aeabi_f2ulz / __aeabi_f2lz)
# vs unrecognised externals that must stop at MissingBlock ("WAOT").
add_executable(sm3dl_native_a32_product_library_native_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_product_library_native_tests.cpp
    tools/sm3dl/native_game_runtime/ctr_thumb_interpreter.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_process.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_memory.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_registry.cpp
    tools/sm3dl/native_game_runtime/sm3dl_gameplay_time.cpp
)
target_include_directories(sm3dl_native_a32_product_library_native_tests PRIVATE
    tools/sm3dl/native_game_runtime
)
target_compile_definitions(sm3dl_native_a32_product_library_native_tests PRIVATE
    SM3DL_WHOLE_AOT_PRODUCT_MODE=1
)
target_link_libraries(sm3dl_native_a32_product_library_native_tests PRIVATE
    sm3dl_native_a32_runtime
    nlohmann_json::nlohmann_json
)
sm3dl_target_defaults(sm3dl_native_a32_product_library_native_tests FOLDER Tests)

add_executable(sm3dl_native_a32_ctr_host_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_ctr_host_tests.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_gx_worker.cpp
)
target_link_libraries(sm3dl_native_a32_ctr_host_tests PRIVATE
    sm3dl_native_a32_ctr_host)
sm3dl_target_defaults(sm3dl_native_a32_ctr_host_tests FOLDER Tests)

add_executable(ctr_layered_romfs_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/ctr_layered_romfs_tests.cpp
)
target_compile_features(ctr_layered_romfs_tests PRIVATE cxx_std_20)
target_link_libraries(ctr_layered_romfs_tests PRIVATE
    sm3dl_native_a32_ctr_host)
sm3dl_target_defaults(ctr_layered_romfs_tests FOLDER Tests)

# Exercise FS IPC through the same service-only host used by the product module.
add_executable(sm3dl_native_a32_ctr_fs_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_ctr_fs_tests.cpp
    tools/sm3dl/native_game_runtime/sm3dl_ctr_filesystem_client_bridge.cpp)
target_link_libraries(sm3dl_native_a32_ctr_fs_tests PRIVATE
    sm3dl_native_a32_ctr_service_host sm3dl_module)
sm3dl_target_defaults(sm3dl_native_a32_ctr_fs_tests FOLDER Tests)

add_executable(sm3dl_native_render_command_stream_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_render_command_stream_tests.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_render_command_stream.cpp
)
target_compile_features(sm3dl_native_render_command_stream_tests PRIVATE cxx_std_20)
target_include_directories(sm3dl_native_render_command_stream_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/three_ds_recomp/include)
sm3dl_target_defaults(sm3dl_native_render_command_stream_tests NO_WARNING_OVERRIDE FOLDER Tests)

# The game language file (sm3dl_game_language.h): reading it never throws (a
# thrown exception ends the Switch build) and the file of the builds before the
# rename is accepted.
add_executable(sm3dl_game_language_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_game_language_tests.cpp
    tools/sm3dl/native_game_runtime/sm3dl_game_language.cpp
    runtime/three_ds_recomp/src/ship/config/ConfigPersistence.cpp
)
target_compile_features(sm3dl_game_language_tests PRIVATE cxx_std_20)
target_include_directories(sm3dl_game_language_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/three_ds_recomp/include)
target_link_libraries(sm3dl_game_language_tests PRIVATE nlohmann_json::nlohmann_json)
sm3dl_target_defaults(sm3dl_game_language_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Lost wakeup / deadlock stress of the render command stream (run under TSan).
add_executable(sm3dl_native_render_command_stream_stress_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_render_command_stream_stress_tests.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_render_command_stream.cpp
)
target_compile_features(sm3dl_native_render_command_stream_stress_tests PRIVATE cxx_std_20)
target_include_directories(sm3dl_native_render_command_stream_stress_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/three_ds_recomp/include)
sm3dl_target_defaults(sm3dl_native_render_command_stream_stress_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Hang watchdog policy and the bounded newlib heap walk (run under ASan).
add_executable(sm3dl_hang_watchdog_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_hang_watchdog_tests.cpp
    tools/sm3dl/native_game_runtime/sm3dl_hang_watchdog.cpp
    tools/sm3dl/native_game_runtime/sm3dl_heap_bin_check.cpp
)
target_compile_features(sm3dl_hang_watchdog_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(sm3dl_hang_watchdog_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Guard-page allocator policy (config/guard_alloc): parsing, layout, quarantine.
add_executable(sm3dl_switch_guard_alloc_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_switch_guard_alloc_tests.cpp
    tools/sm3dl/native_game_runtime/sm3dl_switch_guard_alloc.cpp
)
target_compile_features(sm3dl_switch_guard_alloc_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(sm3dl_switch_guard_alloc_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Switch thread layout policy (config/thread_layout): pure, host-testable.
# The GX worker against a real frontend (synthetic requests, no game data).
add_executable(sm3dl_native_pica_gx_worker_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_gx_worker_tests.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_gx_worker.cpp
)
target_link_libraries(sm3dl_native_pica_gx_worker_tests PRIVATE
    sm3dl_native_pica_frontend sm3dl_native_a32_process)
sm3dl_target_defaults(sm3dl_native_pica_gx_worker_tests FOLDER Tests)

add_executable(sm3dl_native_half_step_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_half_step_tests.cpp
)
target_compile_features(sm3dl_native_half_step_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(sm3dl_native_half_step_tests NO_WARNING_OVERRIDE FOLDER Tests)

add_executable(sm3dl_native_load_boost_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_load_boost_tests.cpp
)
target_compile_features(sm3dl_native_load_boost_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(sm3dl_native_load_boost_tests NO_WARNING_OVERRIDE FOLDER Tests)

add_executable(sm3dl_native_load_cpu_boost_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_load_cpu_boost_tests.cpp
)
target_compile_features(sm3dl_native_load_cpu_boost_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(sm3dl_native_load_cpu_boost_tests NO_WARNING_OVERRIDE FOLDER Tests)

add_executable(sm3dl_switch_thread_layout_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_switch_thread_layout_tests.cpp
)
target_compile_features(sm3dl_switch_thread_layout_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(sm3dl_switch_thread_layout_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Leaving the game with frames in flight (run under ASan and TSan).
add_executable(sm3dl_native_render_shutdown_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_render_shutdown_tests.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_render_command_stream.cpp
)
target_compile_features(sm3dl_native_render_shutdown_tests PRIVATE cxx_std_20)
target_include_directories(sm3dl_native_render_shutdown_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/three_ds_recomp/include)
sm3dl_target_defaults(sm3dl_native_render_shutdown_tests NO_WARNING_OVERRIDE FOLDER Tests)

add_executable(sm3dl_native_preparation_screen_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_preparation_screen_tests.cpp
)
target_compile_features(sm3dl_native_preparation_screen_tests PRIVATE cxx_std_20)
target_include_directories(sm3dl_native_preparation_screen_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/three_ds_recomp/include)
sm3dl_target_defaults(sm3dl_native_preparation_screen_tests NO_WARNING_OVERRIDE FOLDER Tests)

add_executable(ctr_y2r_service_tests EXCLUDE_FROM_ALL
    tools/ctr_services/y2r_service_tests.cpp
)
target_compile_features(ctr_y2r_service_tests PRIVATE cxx_std_20)
set_property(TARGET ctr_y2r_service_tests PROPERTY FOLDER Tests)

# Zstandard (BSD) compresses save states, as Azahar does. Static, library only;
# offline builds provide FETCHCONTENT_SOURCE_DIR_ZSTD like the other packages.
if(NOT TARGET libzstd_static)
    include(FetchContent)
    set(ZSTD_BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
    set(ZSTD_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(ZSTD_BUILD_SHARED OFF CACHE BOOL "" FORCE)
    set(ZSTD_BUILD_STATIC ON CACHE BOOL "" FORCE)
    set(ZSTD_LEGACY_SUPPORT OFF CACHE BOOL "" FORCE)
    set(ZSTD_MULTITHREAD_SUPPORT OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(zstd
        GIT_REPOSITORY https://github.com/facebook/zstd.git
        GIT_TAG v1.5.6
        GIT_SHALLOW TRUE
        SOURCE_SUBDIR build/cmake)
    FetchContent_MakeAvailable(zstd)
endif()
if(NOT TARGET sm3dl_zstd)
    add_library(sm3dl_zstd INTERFACE)
    target_link_libraries(sm3dl_zstd INTERFACE libzstd_static)
    target_include_directories(sm3dl_zstd INTERFACE "${zstd_SOURCE_DIR}/lib")
endif()
target_link_libraries(sm3dl_native_audio_storage_tests PRIVATE sm3dl_zstd)

add_library(sm3dl_native_a32_savestate STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_savestate.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_savestate_load.cpp
    tools/sm3dl/native_game_runtime/sm3dl_savestate_library.cpp
)
target_include_directories(sm3dl_native_a32_savestate PUBLIC
    tools/sm3dl/native_game_runtime
)
target_link_libraries(sm3dl_native_a32_savestate PUBLIC
    nlohmann_json::nlohmann_json
    sm3dl_renderer_contracts
    sm3dl_native_a32_ctr_host
    sm3dl_native_pica_submission
)
target_link_libraries(sm3dl_native_a32_savestate PRIVATE sm3dl_zstd)
sm3dl_target_defaults(sm3dl_native_a32_savestate FOLDER Tools)

# sm3dl_native_pica_gx_worker.cpp: the GSP service object of
# sm3dl_native_a32_ctr_host needs NativePicaGxWorker's type info under
# -fsanitize=vptr (as in sm3dl_native_a32_ctr_host_tests).
add_executable(sm3dl_native_a32_savestate_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_savestate_tests.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_gx_worker.cpp
    runtime/three_ds_recomp/src/ship/config/ConfigPersistence.cpp
)
target_include_directories(sm3dl_native_a32_savestate_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/three_ds_recomp/include)
target_link_libraries(sm3dl_native_a32_savestate_tests PRIVATE
    sm3dl_native_a32_savestate sm3dl_zstd)
sm3dl_target_defaults(sm3dl_native_a32_savestate_tests FOLDER Tests)

# Developer tool: what differs between two states of one game moment.
add_executable(sm3dl_native_a32_savestate_diff EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_savestate_diff.cpp
    runtime/three_ds_recomp/src/ship/config/ConfigPersistence.cpp
)
target_include_directories(sm3dl_native_a32_savestate_diff PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/three_ds_recomp/include)
target_link_libraries(sm3dl_native_a32_savestate_diff PRIVATE
    sm3dl_native_a32_savestate)
sm3dl_target_defaults(sm3dl_native_a32_savestate_diff FOLDER Tools)

if (TARGET sm3dl_native_a32_aot)
    add_executable(sm3dl_native_a32_boot_probe EXCLUDE_FROM_ALL
        tools/sm3dl/native_game_runtime/sm3dl_native_a32_boot_probe.cpp
    )
    target_link_libraries(sm3dl_native_a32_boot_probe PRIVATE
        sm3dl_native_a32_process_image
        sm3dl_native_a32_ctr_host
        sm3dl_native_pica_submission
        sm3dl_native_pica_vulkan_plan
        sm3dl_native_a32_aot
    )
    if(SM3DL_ENABLE_VULKAN_RENDERER AND TARGET three_ds_recomp_shaderc)
        target_link_libraries(sm3dl_native_a32_boot_probe PRIVATE
            three_ds_recomp_shaderc)
        target_compile_definitions(sm3dl_native_a32_boot_probe PRIVATE
            SM3DL_NATIVE_HAS_SHADERC=1)
        add_custom_command(TARGET sm3dl_native_a32_boot_probe POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:three_ds_recomp_shaderc>
                    $<TARGET_FILE_DIR:sm3dl_native_a32_boot_probe>
            COMMENT "Deploying shaderc for sm3dl_native_a32_boot_probe")
    endif()
    sm3dl_target_defaults(sm3dl_native_a32_boot_probe FOLDER Tools)
endif()

# Boot probe with only the whole-AOT (without the SM3DL A32 block registry): works
# for any CTR title whose shards are in SM3DL_WHOLE_AOT_GENERATED_DIR
# (SM3DL_REBUILD_WHOLE_AOT=ON, SM3DL_REGENERATE_WHOLE_AOT=OFF, outside product
# mode). The title profile comes from the ExHeader program id in the process
# manifest (ctr_title_profile.h). Build: tools/ctr/build_title_boot_probe.sh.
if (TARGET sm3dl_native_whole_aot AND NOT SM3DL_WHOLE_AOT_PRODUCT_MODE)
    add_executable(ctr_title_boot_probe EXCLUDE_FROM_ALL
        tools/sm3dl/native_game_runtime/sm3dl_native_a32_boot_probe.cpp
    )
    target_compile_definitions(ctr_title_boot_probe PRIVATE
        SM3DL_BOOT_PROBE_WHOLE_AOT=1)
    target_link_libraries(ctr_title_boot_probe PRIVATE
        sm3dl_native_a32_process_image
        sm3dl_native_a32_ctr_host
        sm3dl_native_pica_submission
        sm3dl_native_pica_vulkan_plan
    )
    if(SM3DL_ENABLE_VULKAN_RENDERER AND TARGET three_ds_recomp_shaderc)
        target_link_libraries(ctr_title_boot_probe PRIVATE
            three_ds_recomp_shaderc)
        target_compile_definitions(ctr_title_boot_probe PRIVATE
            SM3DL_NATIVE_HAS_SHADERC=1)
        add_custom_command(TARGET ctr_title_boot_probe POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:three_ds_recomp_shaderc>
                    $<TARGET_FILE_DIR:ctr_title_boot_probe>
            COMMENT "Deploying shaderc for ctr_title_boot_probe")
    endif()
    sm3dl_target_defaults(ctr_title_boot_probe FOLDER Tools)
endif()
