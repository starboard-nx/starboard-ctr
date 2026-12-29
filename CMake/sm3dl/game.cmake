# The game: the native game runtime, the sm3dl_native_game executable (Sm3dl) and its link options,
# crash diagnostics, the CPU phase probe option and the Vulkan runtime deployment.
# Included from the root CMakeLists.txt, in its scope.

add_library(sm3dl_native_game_runtime STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_scene_view.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_timing_probe.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_scenario_bootstrap.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_frame_rate.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_presentation_pacer.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_temporal_event_ledger.cpp
)
target_include_directories(sm3dl_native_game_runtime PUBLIC
    tools/sm3dl/native_demo_host
    tools/sm3dl/native_game_runtime
    runtime/three_ds_recomp/include
)
target_compile_options(sm3dl_native_game_runtime PRIVATE "${WARNING_OVERRIDE}")
target_link_libraries(sm3dl_native_game_runtime PUBLIC
    sm3dl_native_audio
    sm3dl_native_a32_process
)
if (TARGET sm3dl_native_a32_aot)
    target_link_libraries(sm3dl_native_game_runtime PUBLIC sm3dl_native_a32_aot)
    target_compile_definitions(sm3dl_native_game_runtime PRIVATE
        SM3DL_NATIVE_A32_AOT_AVAILABLE=1)
endif()
sm3dl_target_defaults(sm3dl_native_game_runtime NO_WARNING_OVERRIDE FOLDER Tools)

add_executable(sm3dl_native_game_runtime_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_game_runtime_tests_main.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_frame_rate_tests.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_temporal_event_ledger_tests.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_scene_view_tests.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_timing_probe_tests.cpp
)
target_link_libraries(sm3dl_native_game_runtime_tests PRIVATE sm3dl_native_game_runtime)
sm3dl_target_defaults(sm3dl_native_game_runtime_tests FOLDER Tests)

# Clock verification must also work without the optional legacy cutscene host.
add_executable(sm3dl_presentation_clock_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_frame_rate_tests.cpp
    tools/sm3dl_release/tests/presentation_clock_main.cpp)
target_link_libraries(sm3dl_presentation_clock_tests PRIVATE sm3dl_native_game_runtime)
sm3dl_target_defaults(sm3dl_presentation_clock_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Paced 60 Hz interpolation (header-only governor).
add_executable(sm3dl_native_interpolation_pacing_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_interpolation_pacing_tests.cpp
)
target_compile_features(sm3dl_native_interpolation_pacing_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(sm3dl_native_interpolation_pacing_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Dynamic resolution of the top-screen scene (config/dynamic_resolution;
# header-only controller).
add_executable(sm3dl_native_dynamic_resolution_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_dynamic_resolution_tests.cpp
)
target_compile_features(sm3dl_native_dynamic_resolution_tests PRIVATE cxx_std_20)
target_include_directories(sm3dl_native_dynamic_resolution_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/three_ds_recomp/include)
sm3dl_target_defaults(sm3dl_native_dynamic_resolution_tests NO_WARNING_OVERRIDE FOLDER Tests)

# deko3d backend, pure parts (config/renderer selection; header-only).
add_executable(sm3dl_deko3d_backend_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_deko3d_backend_tests.cpp
)
target_compile_features(sm3dl_deko3d_backend_tests PRIVATE cxx_std_20)
target_include_directories(sm3dl_deko3d_backend_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/three_ds_recomp/include)
sm3dl_target_defaults(sm3dl_deko3d_backend_tests NO_WARNING_OVERRIDE FOLDER Tests)

# deko3d warm-reserve / HD pack budget tier from the newlib heap capacity.
add_executable(sm3dl_deko3d_memory_policy_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_deko3d_memory_policy_tests.cpp
)
target_compile_features(sm3dl_deko3d_memory_policy_tests PRIVATE cxx_std_20)
target_include_directories(sm3dl_deko3d_memory_policy_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/three_ds_recomp/include)
sm3dl_target_defaults(sm3dl_deko3d_memory_policy_tests NO_WARNING_OVERRIDE FOLDER Tests)

# deko3d burst frame recorder, pure parts (capture spec, staging ring, SBURST01).
add_executable(gfx_deko3d_burst_recorder_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/gfx_deko3d_burst_recorder_tests.cpp
)
target_compile_features(gfx_deko3d_burst_recorder_tests PRIVATE cxx_std_20)
target_include_directories(gfx_deko3d_burst_recorder_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/three_ds_recomp/include)
sm3dl_target_defaults(gfx_deko3d_burst_recorder_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Clean-room BC1/BC3 encoder & SBT1 persistent texture cache (verified against texture2ddecoder).
add_executable(sm3dl_sbt_texture_cache_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_sbt_texture_cache_tests.cpp
    runtime/three_ds_recomp/src/fast/sm3dl/sbt_texture_cache.cpp
)
target_compile_features(sm3dl_sbt_texture_cache_tests PRIVATE cxx_std_20)
target_include_directories(sm3dl_sbt_texture_cache_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/three_ds_recomp/include)
target_link_libraries(sm3dl_sbt_texture_cache_tests PRIVATE
    sm3dl_texture2ddecoder)
sm3dl_target_defaults(sm3dl_sbt_texture_cache_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Raw render-target texture copies for OpenGL and deko3d (header-only rules).
add_executable(sm3dl_pica_raw_texture_copy_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_pica_raw_texture_copy_tests.cpp
)
target_compile_features(sm3dl_pica_raw_texture_copy_tests PRIVATE cxx_std_20)
target_include_directories(sm3dl_pica_raw_texture_copy_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/three_ds_recomp/include)
target_link_libraries(sm3dl_pica_raw_texture_copy_tests PRIVATE
    sm3dl_renderer_texture_decode)
sm3dl_target_defaults(sm3dl_pica_raw_texture_copy_tests NO_WARNING_OVERRIDE FOLDER Tests)

# On-screen FPS counter (config/fps_counter; header-only).
add_executable(sm3dl_fps_counter_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_fps_counter_tests.cpp
)
target_compile_features(sm3dl_fps_counter_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(sm3dl_fps_counter_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Late-presentation log (logs/hitches.txt; header-only).
add_executable(sm3dl_hitch_recorder_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_hitch_recorder_tests.cpp
)
target_compile_features(sm3dl_hitch_recorder_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(sm3dl_hitch_recorder_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Startup rotating session logs (sm3dl_session_log_rotation.h; header-only).
add_executable(sm3dl_session_log_rotation_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_session_log_rotation_tests.cpp
)
target_compile_features(sm3dl_session_log_rotation_tests PRIVATE cxx_std_20)
target_include_directories(sm3dl_session_log_rotation_tests PRIVATE
    tools/sm3dl/native_game_runtime
)
sm3dl_target_defaults(sm3dl_session_log_rotation_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Adaptive pacer-wait step pre-preparation policy (header-only).
add_executable(sm3dl_native_step_preprepare_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_step_preprepare_tests.cpp
)
target_compile_features(sm3dl_native_step_preprepare_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(sm3dl_native_step_preprepare_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Guest spike profile (config/guest_spike_ms, logs/guest_spikes.txt;
# header-only).
add_executable(sm3dl_guest_spike_profile_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_guest_spike_profile_tests.cpp
)
target_compile_features(sm3dl_guest_spike_profile_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(sm3dl_guest_spike_profile_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Frame spikes (logs/spikes.txt), vsync clock and the vsync-anchored pacer
# (config/frame_spikes, config/pacer_vsync; --report prints the drift table).
add_executable(sm3dl_frame_spike_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_frame_spike_tests.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_presentation_pacer.cpp
    tools/sm3dl/native_game_runtime/sm3dl_switch_vsync_clock.cpp
)
target_compile_features(sm3dl_frame_spike_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(sm3dl_frame_spike_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Presentation cadence of fps60 (header-only governor and pipeline simulation;
# --report prints the before/after table).
add_executable(sm3dl_native_cadence_governor_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_cadence_governor_tests.cpp
)
target_compile_features(sm3dl_native_cadence_governor_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(sm3dl_native_cadence_governor_tests NO_WARNING_OVERRIDE FOLDER Tests)

# GPU frame time without the window acquire's idle gap (header-only).
add_executable(sm3dl_native_gpu_frame_timer_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_gpu_frame_timer_tests.cpp
)
target_compile_features(sm3dl_native_gpu_frame_timer_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(sm3dl_native_gpu_frame_timer_tests NO_WARNING_OVERRIDE FOLDER Tests)

# config/skip_bottom_screen policy (header-only).
add_executable(sm3dl_native_bottom_screen_skip_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_bottom_screen_skip_tests.cpp
)
target_compile_features(sm3dl_native_bottom_screen_skip_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(sm3dl_native_bottom_screen_skip_tests NO_WARNING_OVERRIDE FOLDER Tests)

# B46: exception self-test helper and non-throwing startup config readers.
add_executable(sm3dl_startup_config_safety_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_startup_config_safety_tests.cpp
)
target_include_directories(sm3dl_startup_config_safety_tests PRIVATE
    tools/sm3dl/native_game_runtime
    runtime/three_ds_recomp/include
)
target_link_libraries(sm3dl_startup_config_safety_tests PRIVATE
    sm3dl_native_control_config
    three_ds_recomp_runtime
)
sm3dl_target_defaults(sm3dl_startup_config_safety_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Startup loading screen: stage mapping, RGBA8888 software rendering (8x8 fallback
# and imstb_truetype.h TTF), bottom-right rotating icon animation, thread safety.
add_executable(sm3dl_switch_loading_screen_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_switch_loading_screen_tests.cpp
)
target_link_libraries(sm3dl_switch_loading_screen_tests PRIVATE
    sm3dl_switch_loading_screen
)
sm3dl_target_defaults(sm3dl_switch_loading_screen_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Switch dynamic AArch64 ELF title-plugin loader (host-testable ELF parser,
# PT_LOAD/PT_TLS layout, relocations, and export lookup).
add_executable(sm3dl_switch_elf_loader_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_switch_elf_loader.cpp
    tools/sm3dl/native_game_runtime/sm3dl_switch_elf_loader_tests.cpp
)
target_include_directories(sm3dl_switch_elf_loader_tests PRIVATE
    tools/sm3dl/native_game_runtime
    tools/sm3dl/native_a32_runtime/upstream
)
sm3dl_target_defaults(sm3dl_switch_elf_loader_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Switch in-console GitHub updater (manifest parsing, ABI gate, HTTPS URL
# allowlist, NRO0/ASET + SHA-256 verification, atomic swap with rollback).
add_executable(sm3dl_switch_updater_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_switch_updater.cpp
    tools/sm3dl/native_game_runtime/sm3dl_switch_updater_tests.cpp
    runtime/sm3dl_module/src/sha256.cpp
)
target_include_directories(sm3dl_switch_updater_tests PRIVATE
    tools/sm3dl/native_game_runtime
    runtime/sm3dl_module/include
)
target_link_libraries(sm3dl_switch_updater_tests PRIVATE
    nlohmann_json::nlohmann_json
)
sm3dl_target_defaults(sm3dl_switch_updater_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Switch static shader precompiler (IVFC/NARC/CGFX + code.bin + DVLB extractor,
# DKP1 pack writer, resumable partial checkpoint log, and stamp verification).
add_executable(sm3dl_switch_shader_precompile_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_switch_shader_precompile.cpp
    tools/sm3dl/native_game_runtime/sm3dl_switch_shader_precompile_tests.cpp
    runtime/three_ds_recomp/src/fast/renderer3ds/pica_gl_shader_dialect.cpp
)
target_include_directories(sm3dl_switch_shader_precompile_tests PRIVATE
    tools/sm3dl/native_game_runtime
    runtime/three_ds_recomp/include
)
target_link_libraries(sm3dl_switch_shader_precompile_tests PRIVATE
    sm3dl_native_pica_frontend
    sm3dl_switch_loading_screen
)
sm3dl_target_defaults(sm3dl_switch_shader_precompile_tests NO_WARNING_OVERRIDE FOLDER Tests)

if(ANDROID)
    add_library(sm3dl_native_game SHARED EXCLUDE_FROM_ALL)
else()
    add_executable(sm3dl_native_game EXCLUDE_FROM_ALL)
endif()
target_sources(sm3dl_native_game PRIVATE
    tools/sm3dl/native_game_runtime/sm3dl_native_game.cpp
    tools/sm3dl/native_game_runtime/sm3dl_product_info.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_game_bootstrap.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_game_launch_profile.cpp
    tools/sm3dl/native_game_runtime/sm3dl_hang_watchdog.cpp
)
if(WIN32)
    target_sources(sm3dl_native_game PRIVATE
        tools/sm3dl/native_game_runtime/sm3dl_windows.manifest)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Relocated packages must resolve the bootstrap library beside the runtime,
    # never accidentally fall back to the publisher's build directory.
    set_target_properties(sm3dl_native_game PROPERTIES
        BUILD_RPATH_USE_ORIGIN TRUE
        BUILD_RPATH "$ORIGIN;$ORIGIN/lib"
        INSTALL_RPATH "$ORIGIN;$ORIGIN/lib")
endif()
set(SM3DL_PRODUCT_PLUGIN 0)
if(SM3DL_DIRECT_AOT_PLUGIN)
    set(SM3DL_PRODUCT_PLUGIN 1)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "NintendoSwitch")
        set_property(TARGET sm3dl_native_game PROPERTY OUTPUT_NAME Sm3dl)
    endif()
    add_custom_target(sm3dl_public_runtime
        DEPENDS sm3dl_native_game sm3dl_title_aot_stub)
    # The separately licensed iMMERSE module, a library of its own beside the
    # runtime (runtime/three_ds_recomp/src/fast/immerse/LICENSE.md).
    set(_sm3dl_immerse_target "")
    if(TARGET sm3dl_immerse)
        add_dependencies(sm3dl_public_runtime sm3dl_immerse)
        set(_sm3dl_immerse_target ",\n  \"immerse\": \"$<TARGET_FILE:sm3dl_immerse>\"")
    endif()
    # The separately licensed DLSS module with NVIDIA's DLSS runtime and the
    # NGX SDK licence (runtime/three_ds_recomp/src/fast/dlss/LICENSE.md), and
    # FidelityFX's FSR runtime (MIT), each beside the runtime.
    if(TARGET sm3dl_dlss AND THREE_DS_RECOMP_DLSS_VK_DLL)
        add_dependencies(sm3dl_public_runtime sm3dl_dlss)
        string(APPEND _sm3dl_immerse_target
            ",\n  \"dlss\": \"$<TARGET_FILE:sm3dl_dlss>\""
            ",\n  \"dlss_runtime\": \"${THREE_DS_RECOMP_DLSS_VK_DLL}\""
            ",\n  \"dlss_license\": \"${THREE_DS_RECOMP_NGX_SOURCE_DIR}/LICENSE.txt\"")
    endif()
    if(THREE_DS_RECOMP_FFX_VK_DLL)
        string(APPEND _sm3dl_immerse_target
            ",\n  \"fidelityfx_runtime\": \"${THREE_DS_RECOMP_FFX_VK_DLL}\"")
    endif()
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/sm3dl-runtime-targets-$<CONFIG>.json"
        CONTENT "{\n  \"format\": \"sm3dl_runtime_targets_v1\",\n  \"source_commit\": \"${GIT_COMMIT_HASH}\",\n  \"runtime\": \"$<TARGET_FILE:sm3dl_native_game>\",\n  \"stub\": \"$<TARGET_FILE:sm3dl_title_aot_stub>\"${_sm3dl_immerse_target}\n}\n")
endif()
set(SM3DL_PRODUCT_NRI 0)
if(THREE_DS_RECOMP_ENABLE_NRI AND SM3DL_ENABLE_VULKAN_RENDERER)
    set(SM3DL_PRODUCT_NRI 1)
endif()
# Reported so the release workflow can refuse a runtime that offers the
# experimental global illumination modes.
set(SM3DL_PRODUCT_EXPERIMENTAL_GI 0)
if(THREE_DS_RECOMP_OFFER_EXPERIMENTAL_GI)
    set(SM3DL_PRODUCT_EXPERIMENTAL_GI 1)
endif()
# Reported so the release workflow can refuse a runtime with developer tools.
set(SM3DL_PRODUCT_DEVELOPER_TOOLS 0)
if(SM3DL_DEVELOPER_TOOLS)
    set(SM3DL_PRODUCT_DEVELOPER_TOOLS 1)
endif()
configure_file(
    tools/sm3dl/native_game_runtime/sm3dl_product_build.h.in
    "${CMAKE_CURRENT_BINARY_DIR}/sm3dl-product/sm3dl_product_build.h" @ONLY)
target_include_directories(sm3dl_native_game PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/sm3dl-product")
get_filename_component(SM3DL_NATIVE_GAME_WORKSPACE_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}" DIRECTORY)
configure_file(
    config/sm3dl_native_game.launch.json.in
    "${CMAKE_CURRENT_BINARY_DIR}/sm3dl_native_game.launch.json"
    @ONLY)
unset(SM3DL_NATIVE_GAME_WORKSPACE_ROOT)

add_executable(sm3dl_native_game_launch_profile_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_game_launch_profile.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_game_launch_profile_tests.cpp
)
target_include_directories(sm3dl_native_game_launch_profile_tests PRIVATE
    tools/sm3dl/native_game_runtime)
target_link_libraries(sm3dl_native_game_launch_profile_tests PRIVATE
    nlohmann_json::nlohmann_json)
# The launch profile asks SDL for the executable's folder (SDL_GetBasePath).
if (TARGET SDL2::SDL2)
    target_link_libraries(sm3dl_native_game_launch_profile_tests PRIVATE SDL2::SDL2)
endif()
target_compile_options(sm3dl_native_game_launch_profile_tests PRIVATE
    "${WARNING_OVERRIDE}")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    target_compile_definitions(sm3dl_native_game_launch_profile_tests PRIVATE
        NOMINMAX)
    set_property(TARGET sm3dl_native_game_launch_profile_tests PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_property(TARGET sm3dl_native_game_launch_profile_tests PROPERTY
    FOLDER Tests)

add_executable(sm3dl_graphics_settings_schedule_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_graphics_settings_schedule.cpp
    tools/sm3dl/native_game_runtime/sm3dl_graphics_settings_schedule_tests.cpp
)
target_include_directories(sm3dl_graphics_settings_schedule_tests PRIVATE
    tools/sm3dl/native_game_runtime)
target_link_libraries(sm3dl_graphics_settings_schedule_tests PRIVATE
    nlohmann_json::nlohmann_json)
target_compile_options(sm3dl_graphics_settings_schedule_tests PRIVATE
    "${WARNING_OVERRIDE}")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    set_property(TARGET sm3dl_graphics_settings_schedule_tests PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_property(TARGET sm3dl_graphics_settings_schedule_tests PROPERTY
    FOLDER Tests)

add_library(sm3dl_native_crash_diagnostics STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_crash_diagnostics.cpp
)
target_include_directories(sm3dl_native_crash_diagnostics PUBLIC
    tools/sm3dl/native_game_runtime
)
target_compile_options(sm3dl_native_crash_diagnostics PRIVATE
    "${WARNING_OVERRIDE}")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    target_compile_definitions(sm3dl_native_crash_diagnostics PRIVATE NOMINMAX)
    target_link_libraries(sm3dl_native_crash_diagnostics PUBLIC dbghelp.lib)
    set_property(TARGET sm3dl_native_crash_diagnostics PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_property(TARGET sm3dl_native_crash_diagnostics PROPERTY FOLDER Tools)

add_executable(sm3dl_native_crash_diagnostics_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_crash_diagnostics_tests.cpp
)
target_link_libraries(sm3dl_native_crash_diagnostics_tests PRIVATE
    sm3dl_native_crash_diagnostics)
target_compile_options(sm3dl_native_crash_diagnostics_tests PRIVATE
    "${WARNING_OVERRIDE}")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    target_compile_definitions(sm3dl_native_crash_diagnostics_tests PRIVATE
        NOMINMAX)
    set_property(TARGET sm3dl_native_crash_diagnostics_tests PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_property(TARGET sm3dl_native_crash_diagnostics_tests PROPERTY FOLDER Tools)
target_include_directories(sm3dl_native_game PRIVATE
    tools/sm3dl/native_demo_host
    tools/sm3dl/native_game_runtime
)
target_link_libraries(sm3dl_native_game PRIVATE
    sm3dl_native_application_host
    sm3dl_native_game_runtime
    sm3dl_native_a32_savestate
    sm3dl_native_control_config)
target_sources(sm3dl_native_game PRIVATE tools/sm3dl/native_game_runtime/sm3dl_game_language.cpp)
if (SM3DL_WHOLE_AOT_GCOV_GENERATE)
    # GCC profile-generate build of the whole-AOT shards (native_runtime.cmake):
    # create the profile directory and flush counters while playing.
    target_compile_definitions(sm3dl_native_game PRIVATE
        SM3DL_WHOLE_AOT_GCOV_GENERATE=1
        "SM3DL_WHOLE_AOT_GCOV_DIR=\"${SM3DL_WHOLE_AOT_GCC_PROFILE_RUNTIME_DIR}\"")
endif()
# Profiling build: the guest spike profile on without config/guest_spike_ms
# (threshold in ms). Needs SM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS=ON. Empty: off.
set(SM3DL_GUEST_SPIKE_DEFAULT_MS "" CACHE STRING
    "Profiling build: guest spike profile threshold in ms, on without a config file (empty: off)")
if (NOT SM3DL_GUEST_SPIKE_DEFAULT_MS STREQUAL "")
    if (NOT SM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS)
        message(FATAL_ERROR "SM3DL_GUEST_SPIKE_DEFAULT_MS needs SM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS=ON")
    endif()
    set_property(SOURCE
        tools/sm3dl/native_game_runtime/sm3dl_native_a32_window_setup.cpp
        APPEND PROPERTY COMPILE_DEFINITIONS
        SM3DL_GUEST_SPIKE_DEFAULT_MS=${SM3DL_GUEST_SPIKE_DEFAULT_MS})
endif()
if (NOT SM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS)
    # The window checks that the run installs no block-entry hook.
    set_property(SOURCE
        tools/sm3dl/native_game_runtime/sm3dl_native_a32_window_setup.cpp
        APPEND PROPERTY COMPILE_DEFINITIONS
        SM3DL_WHOLE_AOT_NO_BLOCK_ENTRY_HOOKS=1)
endif()
add_library(sm3dl_native_game_window STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_window.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_window_setup.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_window_frame.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_window_pacing.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_window_guest_step.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_window_present.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_window_perf_log.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_gx_worker.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_guest_profile.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_window_savestate.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_candidate_dispatch.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_projection_policy.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_window_input.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_settings_menu_runtime.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_settings_menu_draw.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_settings_menu_overlay.cpp
    tools/sm3dl/native_game_runtime/ctr_game_font.cpp
    tools/sm3dl/native_game_runtime/ctr_layout_image.cpp
    tools/sm3dl/native_game_runtime/starboard_title_overlay.cpp
    tools/sm3dl/native_game_runtime/starboard_single_screen_chrome.cpp
    tools/sm3dl/native_game_runtime/starboard_controller_diagram.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_window_summary.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_preparation_screen.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_render_command_stream.cpp
    tools/sm3dl/native_game_runtime/sm3dl_heap_bin_check.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_pcm_diagnostics.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_controls_settings_panel.cpp
    tools/sm3dl/native_game_runtime/sm3dl_game_language_panel.cpp
    tools/sm3dl/native_game_runtime/sm3dl_video_settings_panel.cpp
    tools/sm3dl/native_game_runtime/sm3dl_savestate_panel.cpp
    tools/sm3dl/native_game_runtime/sm3dl_savestate_settings.cpp
    tools/sm3dl/native_game_runtime/sm3dl_scene_environment.cpp
    tools/sm3dl/native_game_runtime/sm3dl_scene_environment_blend.cpp
    tools/sm3dl/native_game_runtime/sm3dl_light_gizmo.cpp
    tools/sm3dl/native_game_runtime/sm3dl_scene_environment_codec.cpp
    tools/sm3dl/native_game_runtime/sm3dl_scene_environment_panel.cpp
    tools/sm3dl/native_game_runtime/sm3dl_graphics_settings_schedule.cpp
)
target_include_directories(sm3dl_native_game_window PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/sm3dl-product"
    tools/sm3dl/native_demo_host
    tools/sm3dl/native_game_runtime
)
target_link_libraries(sm3dl_native_game_window PUBLIC
    sm3dl_native_application_host
    sm3dl_native_game_runtime
    sm3dl_native_a32_savestate
    sm3dl_native_control_config
    sm3dl_native_a32_input
    sm3dl_native_a32_process_image
    sm3dl_native_a32_ctr_host
    sm3dl_native_pica_composition
    sm3dl_native_pica_submission
    sm3dl_native_pica_semantic_trace
    sm3dl_native_pica_vulkan_bridge
)
target_compile_definitions(sm3dl_native_game_window PRIVATE
    SM3DL_NATIVE_A32_WINDOW_AVAILABLE=1)
target_compile_options(sm3dl_native_game_window PRIVATE "${WARNING_OVERRIDE}")
option(STARBOARD_ENABLE_PCH
    "Enable precompiled headers on heavy runtime libraries for faster local incremental builds"
    OFF)
if (STARBOARD_ENABLE_PCH)
    target_precompile_headers(sm3dl_native_game_window PRIVATE
        <algorithm>
        <array>
        <atomic>
        <chrono>
        <cmath>
        <cstdint>
        <filesystem>
        <fstream>
        <functional>
        <iostream>
        <map>
        <memory>
        <mutex>
        <optional>
        <sstream>
        <string>
        <string_view>
        <thread>
        <unordered_map>
        <vector>
        <nlohmann/json.hpp>
        <imgui.h>
    )
endif()
if (SM3DL_WHOLE_AOT_GCOV_GENERATE)
    target_compile_definitions(sm3dl_native_game_window PRIVATE
        SM3DL_WHOLE_AOT_GCOV_GENERATE=1
        "SM3DL_WHOLE_AOT_GCOV_DIR=\"${SM3DL_WHOLE_AOT_GCC_PROFILE_RUNTIME_DIR}\"")
endif()
if (SM3DL_DEVELOPER_TOOLS)
    target_compile_definitions(sm3dl_native_game_window PRIVATE SM3DL_DEVELOPER_TOOLS=1)
endif()
if (TARGET sm3dl_native_a32_aot)
    target_link_libraries(sm3dl_native_game_window PUBLIC sm3dl_native_a32_aot)
endif()
if (SM3DL_DIRECT_AOT_PLUGIN)
    if (NOT CMAKE_SYSTEM_NAME STREQUAL "NintendoSwitch")
        target_link_libraries(sm3dl_native_game_window PUBLIC sm3dl_title_aot_stub)
    endif()
    target_compile_definitions(sm3dl_native_game_window PRIVATE
        SM3DL_REQUIRE_WHOLE_AOT_PLUGIN_V2=1
        SM3DL_NATIVE_DIRECT_AOT_PLUGIN=1)
endif()
if (SM3DL_WHOLE_AOT_PRODUCT_MODE)
    target_link_libraries(sm3dl_native_game_window PUBLIC sm3dl_native_crash_diagnostics)
    target_compile_definitions(sm3dl_native_game_window PRIVATE SM3DL_WHOLE_AOT_PRODUCT_MODE=1)
endif()
sm3dl_target_defaults(sm3dl_native_game_window NO_WARNING_OVERRIDE FOLDER Tools)

if (TARGET sm3dl_native_a32_aot OR TARGET sm3dl_native_whole_aot OR
    SM3DL_DIRECT_AOT_PLUGIN)
    if(SM3DL_DEVELOPER_TOOLS)
        target_compile_definitions(sm3dl_native_game PRIVATE SM3DL_DEVELOPER_TOOLS=1)
        add_executable(sm3dl_video_settings_tests EXCLUDE_FROM_ALL
            tools/sm3dl/native_game_runtime/sm3dl_video_settings_tests.cpp)
        sm3dl_target_defaults(sm3dl_video_settings_tests FOLDER Tests)
        # The scene environment runtime's developer hot reload.
        add_executable(sm3dl_environment_tests EXCLUDE_FROM_ALL
            tools/sm3dl/native_game_runtime/sm3dl_scene_environment_tests.cpp
            tools/sm3dl/native_game_runtime/sm3dl_scene_environment.cpp
            tools/sm3dl/native_game_runtime/sm3dl_scene_environment_blend.cpp
            tools/sm3dl/native_game_runtime/sm3dl_scene_environment_codec.cpp
            tools/sm3dl/native_game_runtime/sm3dl_light_gizmo.cpp)
        target_include_directories(sm3dl_environment_tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/native_game_runtime")
        target_compile_definitions(sm3dl_environment_tests PRIVATE SM3DL_DEVELOPER_TOOLS=1)
        target_link_libraries(sm3dl_environment_tests PRIVATE three_ds_recomp_runtime)
        sm3dl_target_defaults(sm3dl_environment_tests FOLDER Tests)
    endif()
    target_link_libraries(sm3dl_native_game PRIVATE
        sm3dl_native_game_window)
    if (SM3DL_DIRECT_AOT_PLUGIN)
        target_compile_definitions(sm3dl_native_game PRIVATE
            SM3DL_REQUIRE_WHOLE_AOT_PLUGIN_V2=1
            SM3DL_NATIVE_DIRECT_AOT_PLUGIN=1)
    endif()
    target_compile_definitions(sm3dl_native_game PRIVATE
        SM3DL_NATIVE_A32_WINDOW_AVAILABLE=1)
endif()
target_compile_options(sm3dl_native_game PRIVATE "${WARNING_OVERRIDE}")
if (SM3DL_WHOLE_AOT_PRODUCT_MODE)
    target_link_libraries(sm3dl_native_game PRIVATE
        sm3dl_native_crash_diagnostics)
    target_compile_definitions(sm3dl_native_game PRIVATE
        SM3DL_WHOLE_AOT_PRODUCT_MODE=1)
    if (CMAKE_SYSTEM_NAME STREQUAL "Windows" AND NOT SM3DL_FAST_DEV_LINK)
        set(_sm3dl_whole_aot_symbol_dir "${CMAKE_CURRENT_BINARY_DIR}/symbols")
        file(MAKE_DIRECTORY "${_sm3dl_whole_aot_symbol_dir}")
        # /DEBUG keeps unreferenced functions and data unless /OPT:REF is explicit. Identical-code folding
        # (/OPT:ICF) stays off: it can merge functions whose addresses the code compares.
        target_link_options(sm3dl_native_game PRIVATE
            "/DEBUG:FULL"
            "/OPT:REF"
            "/PDB:${_sm3dl_whole_aot_symbol_dir}/sm3dl_native_game.pdb"
            "/MAP:${_sm3dl_whole_aot_symbol_dir}/sm3dl_native_game.map")
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Windows")
        target_link_options(sm3dl_native_game PRIVATE
            "/DEBUG:NONE"
            "/INCREMENTAL:NO"
            "/OPT:NOREF"
            "/OPT:NOICF")
    endif()
endif()
option(SM3DL_ENABLE_CPU_PHASE_PROBE
    "Developer-only Windows main-thread CPU/wall accounting (not clean performance timing)" OFF)
if(SM3DL_ENABLE_CPU_PHASE_PROBE)
    foreach(_cpu_probe_target IN ITEMS sm3dl_native_a32_process_core sm3dl_native_a32_process
            sm3dl_native_a32_ctr_host sm3dl_native_pica_submission
            sm3dl_native_pica_vulkan_plan sm3dl_native_game_window sm3dl_native_game)
        target_compile_definitions(${_cpu_probe_target} PRIVATE SM3DL_ENABLE_CPU_PHASE_PROBE=1)
    endforeach()
    unset(_cpu_probe_target)
endif()

set(_sm3dl_vulkan_hosts
    sm3dl_module_host
    sm3dl_native_game)
if(SM3DL_ENABLE_VULKAN_RENDERER AND TARGET three_ds_recomp_shaderc)
    if(TARGET sm3dl_native_pica_default_pack)
        add_dependencies(sm3dl_native_game
            sm3dl_native_pica_default_pack)
    endif()
    foreach(sm3dl_vulkan_host IN LISTS _sm3dl_vulkan_hosts)
        add_custom_command(TARGET ${sm3dl_vulkan_host} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:three_ds_recomp_shaderc>
                    $<TARGET_FILE_DIR:${sm3dl_vulkan_host}>
            COMMENT "Deploying shaderc for ${sm3dl_vulkan_host}"
        )
    endforeach()
endif()
if(COMMAND three_ds_recomp_deploy_nri_runtime)
    foreach(sm3dl_vulkan_host IN LISTS _sm3dl_vulkan_hosts)
        three_ds_recomp_deploy_nri_runtime(${sm3dl_vulkan_host})
    endforeach()
endif()
unset(_sm3dl_vulkan_hosts)
sm3dl_target_defaults(sm3dl_native_game NO_WARNING_OVERRIDE)
if (NOT CMAKE_SYSTEM_NAME STREQUAL "NintendoSwitch")
    # The window session holds a SwitchVsyncClock on every platform; outside
    # the Switch the .cpp has only the stubs (Start() returns false). Without
    # it the Linux link failed (~SwitchVsyncClock undefined).
    target_sources(sm3dl_native_game PRIVATE
        tools/sm3dl/native_game_runtime/sm3dl_switch_vsync_clock.cpp)
endif()
if (CMAKE_SYSTEM_NAME STREQUAL "NintendoSwitch")
    # Core and priority placement for every pthread (see the source).
    target_sources(sm3dl_native_game PRIVATE
        tools/sm3dl/native_game_runtime/sm3dl_switch_threads.cpp
        # Clocks for logs/perf.txt (sys-clk IPC, read only).
        tools/sm3dl/native_game_runtime/sm3dl_switch_clocks.cpp
        # Display vsync clock (config/pacer_vsync, config/frame_spikes).
        tools/sm3dl/native_game_runtime/sm3dl_switch_vsync_clock.cpp
        # First-boot static shader precompiler (romfs.bin + code.bin -> DKP1 pack).
        tools/sm3dl/native_game_runtime/sm3dl_switch_shader_precompile.cpp
        # Guard pages for one malloc size range (config/guard_alloc) and the
        # libnx exception handler that reports faults to logs/hang.txt.
        tools/sm3dl/native_game_runtime/sm3dl_switch_guard_alloc.cpp)
    target_link_options(sm3dl_native_game PRIVATE -Wl,--wrap=pthread_create -Wl,--wrap=threadCreate
        -Wl,--wrap=SDL_SetThreadPriority
        -Wl,--wrap=hidLaShowControllerSupport -Wl,--wrap=hidLaShowControllerSupportForSystem
        -Wl,--wrap=_malloc_r -Wl,--wrap=_memalign_r -Wl,--wrap=_free_r -Wl,--wrap=_realloc_r
        -Wl,--wrap=_calloc_r -Wl,--wrap=_malloc_usable_size_r)
    # Heap size for emulator test builds. 0 (default, the console build): libnx
    # takes all available memory. Ryujinx zero-fills the whole heap at start
    # (3.7 GB resident before the game allocates anything), which this laptop
    # cannot spare next to its owner's apps; a test build sets e.g. 2048.
    set(SM3DL_SWITCH_HEAP_MB 0 CACHE STRING
        "Heap size in MiB for the NRO (0: all available memory)")
    target_sources(sm3dl_native_game PRIVATE
        tools/sm3dl/native_game_runtime/sm3dl_switch_heap_size.cpp)
    set_source_files_properties(tools/sm3dl/native_game_runtime/sm3dl_switch_heap_size.cpp
        PROPERTIES COMPILE_DEFINITIONS "SM3DL_SWITCH_HEAP_MB=${SM3DL_SWITCH_HEAP_MB}")
    # Name and icon shown by the homebrew menu; another title sets its own.
    set(SM3DL_SWITCH_NRO_NAME
        "Super Mario 3D Land" CACHE STRING
        "Homebrew menu name of the NRO")
    set(SM3DL_SWITCH_NRO_AUTHOR "Starboard" CACHE STRING
        "Homebrew menu author of the NRO")
    # The homebrew menu's version (at most 15 characters): the build kit
    # puts the source commit in it so a tester's report names the code.
    set(SM3DL_SWITCH_NRO_VERSION "0.1.0" CACHE STRING
        "Homebrew menu version of the NRO")
    set(SM3DL_SWITCH_NRO_ICON
        "${CMAKE_CURRENT_SOURCE_DIR}/res/switch/icon.jpg" CACHE FILEPATH
        "256x256 JPEG icon of the NRO")
    option(SM3DL_ENABLE_SWITCH_UPDATER
        "Enable opt-in in-console GitHub Releases updater in the Switch Settings menu (requires SM3DL_DIRECT_AOT_PLUGIN=ON)"
        OFF)
    set(SM3DL_SWITCH_UPDATE_MANIFEST_URL
        "https://github.com/starboard-nx/sm3dl-switch/releases/latest/download/sm3dl-switch-release.json"
        CACHE STRING
        "Default GitHub Releases manifest URL for the opt-in Switch updater (overrideable via config/update_url)")
    option(SM3DL_SWITCH_UPDATER_LOCAL_TEST
        "TEST BUILDS ONLY: the updater also accepts SM3DL_SWITCH_UPDATER_LOCAL_TEST_PREFIX<port>/ (a test server)"
        OFF)
    set(SM3DL_SWITCH_UPDATER_LOCAL_TEST_PREFIX "http://127.0.0.1:" CACHE STRING
        "TEST BUILDS ONLY: plain-HTTP prefix the updater accepts with SM3DL_SWITCH_UPDATER_LOCAL_TEST (a numeric IPv4 address and a colon: 127.0.0.1 for the emulator, the test PC's LAN address for a console)")
    if (SM3DL_ENABLE_SWITCH_UPDATER)
        if (NOT SM3DL_DIRECT_AOT_PLUGIN)
            message(FATAL_ERROR "SM3DL_ENABLE_SWITCH_UPDATER requires SM3DL_DIRECT_AOT_PLUGIN=ON")
        endif()
        target_sources(sm3dl_native_game_window PRIVATE
            tools/sm3dl/native_game_runtime/sm3dl_switch_updater.cpp
            runtime/sm3dl_module/src/sha256.cpp)
        target_include_directories(sm3dl_native_game_window PRIVATE
            runtime/sm3dl_module/include)
        target_compile_definitions(sm3dl_native_game_window PRIVATE
            SM3DL_ENABLE_SWITCH_UPDATER=1
            SM3DL_ENABLE_SWITCH_UPDATER_CURL=1)
        # Scope version/URL/local-test macros to the few translation units that
        # read them so version or manifest-URL bumps rebuild ~5 files instead of 49.
        set_property(SOURCE
            tools/sm3dl/native_game_runtime/sm3dl_native_a32_window.cpp
            tools/sm3dl/native_game_runtime/sm3dl_native_settings_menu_runtime.cpp
            tools/sm3dl/native_game_runtime/sm3dl_native_settings_menu_overlay.cpp
            tools/sm3dl/native_demo_host/sm3dl_demo_host_context.cpp
            tools/sm3dl/native_game_runtime/sm3dl_native_game.cpp
            APPEND PROPERTY COMPILE_DEFINITIONS
                "SM3DL_SWITCH_APP_VERSION=\"${SM3DL_SWITCH_NRO_VERSION}\"")
        set_property(SOURCE
            tools/sm3dl/native_game_runtime/sm3dl_native_settings_menu_runtime.cpp
            tools/sm3dl/native_game_runtime/sm3dl_native_settings_menu_overlay.cpp
            APPEND PROPERTY COMPILE_DEFINITIONS
                "SM3DL_SWITCH_UPDATE_MANIFEST_URL=\"${SM3DL_SWITCH_UPDATE_MANIFEST_URL}\"")
        if (SM3DL_SWITCH_UPDATER_LOCAL_TEST)
            message(WARNING "SM3DL_SWITCH_UPDATER_LOCAL_TEST is ON: a test build, never a release")
            if (NOT SM3DL_SWITCH_UPDATER_LOCAL_TEST_PREFIX MATCHES "^http://[0-9]+\\.[0-9]+\\.[0-9]+\\.[0-9]+:$")
                message(FATAL_ERROR "SM3DL_SWITCH_UPDATER_LOCAL_TEST_PREFIX must be http://<IPv4 address>: (got '${SM3DL_SWITCH_UPDATER_LOCAL_TEST_PREFIX}')")
            endif()
            message(WARNING "SM3DL_SWITCH_UPDATER_LOCAL_TEST_PREFIX: ${SM3DL_SWITCH_UPDATER_LOCAL_TEST_PREFIX}")
            set_property(SOURCE
                tools/sm3dl/native_game_runtime/sm3dl_switch_updater.cpp
                APPEND PROPERTY COMPILE_DEFINITIONS
                    "SM3DL_SWITCH_UPDATER_LOCAL_TEST=1"
                    "SM3DL_SWITCH_UPDATER_LOCAL_TEST_PREFIX=\"${SM3DL_SWITCH_UPDATER_LOCAL_TEST_PREFIX}\"")
        endif()
        target_compile_definitions(sm3dl_native_game PRIVATE
            SM3DL_ENABLE_SWITCH_UPDATER=1)
        target_link_libraries(sm3dl_native_game PRIVATE
            curl z)
    endif()
    # B46: devkitA64 GCC 15.2.0 compiles libgcc.a(unwind-dw2.o) with
    # chkfeat-guarded ARMv9.4 FEAT_GCS instructions (mrs x1, gcspr_el0 and
    # gcspopm). On Switch hardware (Cortex-A57, ARMv8.0) chkfeat is a NOP so
    # those branches are never taken, but Ryujinx 1.3.3's JIT compiles the
    # untaken branch on the first C++ throw and aborts the emulator even when
    # the exception is caught. Link a patched unwind-dw2.o ahead of -lgcc and
    # verify the linked ELF contains zero FEAT_GCS unwind instructions.
    option(SM3DL_KIT_RUST_TOOLS
        "Use Rust starboard-kit-tools for Switch unwind patch and ELF checks (OFF falls back to Python)" ON)
    set(SM3DL_KIT_TOOLS_BIN "" CACHE FILEPATH
        "Optional explicit path to starboard-kit-tools binary")
    set(_sm3dl_kit_tools_exe "")
    if (SM3DL_KIT_RUST_TOOLS)
        set(_sm3dl_kit_tools_candidates)
        if (SM3DL_KIT_TOOLS_BIN)
            list(APPEND _sm3dl_kit_tools_candidates "${SM3DL_KIT_TOOLS_BIN}")
        endif()
        if (DEFINED STARBOARD_RECOMP_DIR AND STARBOARD_RECOMP_DIR)
            list(APPEND _sm3dl_kit_tools_candidates
                "${STARBOARD_RECOMP_DIR}/target/x86_64-unknown-linux-musl/release/starboard-kit-tools"
                "${STARBOARD_RECOMP_DIR}/target/aarch64-unknown-linux-musl/release/starboard-kit-tools"
                "${STARBOARD_RECOMP_DIR}/target/release/starboard-kit-tools"
            )
        endif()
        list(APPEND _sm3dl_kit_tools_candidates
            "/opt/sm3dl-aot/starboard-kit-tools"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/native_a32_runtime/rust_aot/target/x86_64-unknown-linux-musl/release/starboard-kit-tools"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/native_a32_runtime/rust_aot/target/release/starboard-kit-tools"
        )
        foreach(_sm3dl_kt_cand IN LISTS _sm3dl_kit_tools_candidates)
            if (_sm3dl_kt_cand AND EXISTS "${_sm3dl_kt_cand}")
                execute_process(
                    COMMAND "${_sm3dl_kt_cand}" --help
                    RESULT_VARIABLE _sm3dl_kt_rc
                    OUTPUT_QUIET ERROR_QUIET)
                if (_sm3dl_kt_rc EQUAL 0)
                    set(_sm3dl_kit_tools_exe "${_sm3dl_kt_cand}")
                    break()
                endif()
            endif()
        endforeach()
    endif()
    set(_sm3dl_switch_unwind_obj "${CMAKE_CURRENT_BINARY_DIR}/unwind-dw2-nogcs.o")
    if (_sm3dl_kit_tools_exe)
        message(STATUS "Switch libgcc unwind patch & ELF check: Rust (${_sm3dl_kit_tools_exe})")
        add_custom_command(
            OUTPUT "${_sm3dl_switch_unwind_obj}"
            COMMAND "${_sm3dl_kit_tools_exe}"
                patch-unwind
                --compiler "${CMAKE_CXX_COMPILER}"
                --ar "${CMAKE_AR}"
                --output "${_sm3dl_switch_unwind_obj}"
                -- -march=armv8-a+crc+crypto -mtune=cortex-a57 -mtp=soft -fPIE
            DEPENDS "${_sm3dl_kit_tools_exe}"
            COMMENT "Stripping unreachable FEAT_GCS instructions from libgcc unwind-dw2.o (Rust)"
            VERBATIM)
    else()
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        message(STATUS "Switch libgcc unwind patch & ELF check: Python fallback")
        add_custom_command(
            OUTPUT "${_sm3dl_switch_unwind_obj}"
            COMMAND ${Python3_EXECUTABLE}
                "${CMAKE_CURRENT_SOURCE_DIR}/port/patch-switch-libgcc-unwind.py"
                --compiler "${CMAKE_CXX_COMPILER}"
                --ar "${CMAKE_AR}"
                --output "${_sm3dl_switch_unwind_obj}"
                -- -march=armv8-a+crc+crypto -mtune=cortex-a57 -mtp=soft -fPIE
            DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/port/patch-switch-libgcc-unwind.py"
            COMMENT "Stripping unreachable FEAT_GCS instructions from libgcc unwind-dw2.o"
            VERBATIM)
    endif()
    set_source_files_properties("${_sm3dl_switch_unwind_obj}" PROPERTIES
        EXTERNAL_OBJECT TRUE
        GENERATED TRUE)
    target_sources(sm3dl_native_game PRIVATE "${_sm3dl_switch_unwind_obj}")
    if (_sm3dl_kit_tools_exe)
        add_custom_command(TARGET sm3dl_native_game POST_BUILD
            COMMAND "${_sm3dl_kit_tools_exe}"
                check-elf "$<TARGET_FILE:sm3dl_native_game>"
            COMMENT "Verifying sm3dl_native_game ELF has no FEAT_GCS unwind instructions (Rust)"
            VERBATIM)
    else()
        add_custom_command(TARGET sm3dl_native_game POST_BUILD
            COMMAND ${Python3_EXECUTABLE}
                "${CMAKE_CURRENT_SOURCE_DIR}/port/patch-switch-libgcc-unwind.py"
                --check-elf "$<TARGET_FILE:sm3dl_native_game>"
            COMMENT "Verifying sm3dl_native_game ELF has no FEAT_GCS unwind instructions"
            VERBATIM)
    endif()
    nx_generate_nacp(sm3dl_native_game.nacp
        NAME "${SM3DL_SWITCH_NRO_NAME}"
        AUTHOR "${SM3DL_SWITCH_NRO_AUTHOR}"
        VERSION "${SM3DL_SWITCH_NRO_VERSION}")
    nx_create_nro(sm3dl_native_game
        NACP sm3dl_native_game.nacp
        ICON ${SM3DL_SWITCH_NRO_ICON})

    # Prebuilt Switch runtime bundle: every dump-independent port and third-party
    # static library, the dump-free game/entry/helper units, plus the patched
    # unwind object. Built without any game files (kit/build-prebuilt-runtime.sh)
    # so end users compile only generated whole-AOT code and the 12-line heap size.
    add_library(sm3dl_switch_kit_support STATIC EXCLUDE_FROM_ALL
        tools/sm3dl/native_game_runtime/sm3dl_native_game_bootstrap.cpp
        tools/sm3dl/native_game_runtime/sm3dl_game_language.cpp
        tools/sm3dl/native_game_runtime/sm3dl_product_info.cpp
        tools/sm3dl/native_game_runtime/sm3dl_native_game_launch_profile.cpp
        tools/sm3dl/native_game_runtime/sm3dl_native_compiled_functions.cpp
        tools/sm3dl/native_game_runtime/sm3dl_hang_watchdog.cpp
        tools/sm3dl/native_game_runtime/sm3dl_native_guest_overrides.cpp
        tools/sm3dl/native_game_runtime/sm3dl_switch_clocks.cpp
        tools/sm3dl/native_game_runtime/sm3dl_switch_vsync_clock.cpp
    )
    target_include_directories(sm3dl_switch_kit_support PRIVATE
        "${CMAKE_CURRENT_BINARY_DIR}/sm3dl-product"
        tools/sm3dl/native_demo_host
        tools/sm3dl/native_game_runtime
        "${SM3DL_PINNED_A32_ROOT}"
        "${SM3DL_PINNED_A32_ROOT}/recomp"
        tools/sm3dl/native_a32_runtime
        tools/sm3dl/native_a32_runtime/mass_cpp
    )
    target_link_libraries(sm3dl_switch_kit_support PRIVATE
        sm3dl_native_game_window
        sm3dl_native_a32_runtime
        nlohmann_json::nlohmann_json
    )
    target_compile_definitions(sm3dl_switch_kit_support PRIVATE
        SM3DL_NATIVE_A32_WINDOW_AVAILABLE=1
        SM3DL_NATIVE_GENERATED_WHOLE_AOT=1
        SM3DL_GUEST_OVERRIDES=1
        SM3DL_WHOLE_AOT_USE_STATIC_DECL=1
    )
    if (SM3DL_WHOLE_AOT_LEAN_STATS)
        target_compile_definitions(sm3dl_switch_kit_support PRIVATE
            SM3DL_WHOLE_AOT_LEAN_STATS=1)
    endif()
    if (NOT SM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS)
        target_compile_definitions(sm3dl_switch_kit_support PRIVATE
            SM3DL_WHOLE_AOT_NO_BLOCK_ENTRY_HOOKS=1)
    endif()
    target_compile_options(sm3dl_switch_kit_support PRIVATE "${WARNING_OVERRIDE}")
    sm3dl_target_defaults(sm3dl_switch_kit_support NO_WARNING_OVERRIDE FOLDER Tools)

    add_library(sm3dl_switch_asm_helpers STATIC EXCLUDE_FROM_ALL
        tools/sm3dl/native_game_runtime/sm3dl_whole_aot_asm_helpers.cpp
    )
    target_include_directories(sm3dl_switch_asm_helpers PRIVATE
        tools/sm3dl/native_game_runtime
        "${SM3DL_PINNED_A32_ROOT}"
        "${SM3DL_PINNED_A32_ROOT}/recomp"
        tools/sm3dl/native_a32_runtime
        tools/sm3dl/native_a32_runtime/mass_cpp
    )
    target_link_libraries(sm3dl_switch_asm_helpers PRIVATE
        sm3dl_native_a32_runtime
        nlohmann_json::nlohmann_json
    )
    target_compile_definitions(sm3dl_switch_asm_helpers PRIVATE
        SM3DL_NATIVE_GENERATED_WHOLE_AOT=1
    )
    if (SM3DL_WHOLE_AOT_LEAN_STATS)
        target_compile_definitions(sm3dl_switch_asm_helpers PRIVATE
            SM3DL_WHOLE_AOT_LEAN_STATS=1)
    endif()
    if (NOT SM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS)
        target_compile_definitions(sm3dl_switch_asm_helpers PRIVATE
            SM3DL_WHOLE_AOT_NO_BLOCK_ENTRY_HOOKS=1)
    endif()
    target_compile_options(sm3dl_switch_asm_helpers PRIVATE
        "${WARNING_OVERRIDE}" -pipe -O3 -fno-fast-math -ffp-contract=off)
    sm3dl_target_defaults(sm3dl_switch_asm_helpers NO_WARNING_OVERRIDE FOLDER Tools)

    # Standalone entry & --wrap objects linked directly into the consumer ELF so
    # main() and linker-wrapped pthread/malloc hooks are never dropped by archive order.
    add_library(sm3dl_switch_kit_entry_objs OBJECT EXCLUDE_FROM_ALL
        tools/sm3dl/native_game_runtime/sm3dl_native_game.cpp
        tools/sm3dl/native_game_runtime/sm3dl_switch_threads.cpp
        tools/sm3dl/native_game_runtime/sm3dl_switch_guard_alloc.cpp
    )
    target_include_directories(sm3dl_switch_kit_entry_objs PRIVATE
        "${CMAKE_CURRENT_BINARY_DIR}/sm3dl-product"
        tools/sm3dl/native_demo_host
        tools/sm3dl/native_game_runtime
    )
    target_link_libraries(sm3dl_switch_kit_entry_objs PRIVATE
        sm3dl_native_game_window
    )
    target_compile_definitions(sm3dl_switch_kit_entry_objs PRIVATE
        SM3DL_NATIVE_A32_WINDOW_AVAILABLE=1
    )
    target_compile_options(sm3dl_switch_kit_entry_objs PRIVATE "${WARNING_OVERRIDE}")
    sm3dl_target_defaults(sm3dl_switch_kit_entry_objs NO_WARNING_OVERRIDE FOLDER Tools)

    set(_sm3dl_switch_prebuilt_targets
        three_ds_recomp_runtime
        ImGui
        stb
        libzip::zip
        tinyxml2::tinyxml2
        prism
        monocypher
        spdlog::spdlog
        libzstd_static
        renderer_3ds_pica_core
        renderer_extension_core
        sm3dl_renderer_texture_decode
        sm3dl_renderer_fragment_lighting
        renderer_3ds_tev_program
        sm3dl_switch_loading_screen
        sm3dl_native_application_host
        sm3dl_native_audio
        sm3dl_native_a32_runtime
        sm3dl_native_a32_process_core
        sm3dl_native_game_runtime
        sm3dl_native_a32_process_image
        sm3dl_native_pica_frontend
        sm3dl_native_pica_transfer
        sm3dl_native_pica_submission
        sm3dl_native_pica_composition
        sm3dl_native_pica_vulkan_plan
        sm3dl_native_pica_semantic_trace
        sm3dl_native_pica_vulkan_bridge
        three_ds_recomp_input
        sm3dl_native_control_config
        sm3dl_native_a32_input
        sm3dl_native_a32_ctr_host
        sm3dl_native_a32_savestate
        sm3dl_native_game_window
        sm3dl_switch_kit_support
    )
    add_custom_target(sm3dl_switch_prebuilt_runtime
        DEPENDS
            ${_sm3dl_switch_prebuilt_targets}
            sm3dl_switch_asm_helpers
            sm3dl_switch_kit_entry_objs
            "${_sm3dl_switch_unwind_obj}")
    set(_sm3dl_prebuilt_libs_json "")
    foreach(_sm3dl_ptgt IN LISTS _sm3dl_switch_prebuilt_targets)
        if(_sm3dl_prebuilt_libs_json)
            string(APPEND _sm3dl_prebuilt_libs_json ",\n")
        endif()
        string(APPEND _sm3dl_prebuilt_libs_json "    \"$<TARGET_FILE:${_sm3dl_ptgt}>\"")
    endforeach()
    set(_sm3dl_prebuilt_uam_lib "")
    set(_sm3dl_prebuilt_uam_inc "")
    set(_sm3dl_prebuilt_has_uam "false")
    if(UAM_LIBRARY)
        set(_sm3dl_prebuilt_uam_lib "${UAM_LIBRARY}")
        set(_sm3dl_prebuilt_uam_inc "${UAM_INCLUDE_DIR}")
        set(_sm3dl_prebuilt_has_uam "true")
    endif()
    set(_sm3dl_prebuilt_beh "false")
    if(SM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS)
        set(_sm3dl_prebuilt_beh "true")
    endif()
    set(_sm3dl_prebuilt_lean "false")
    if(SM3DL_WHOLE_AOT_LEAN_STATS)
        set(_sm3dl_prebuilt_lean "true")
    endif()
    include(FetchContent)
    FetchContent_GetProperties(ThreadPool SOURCE_DIR _sm3dl_threadpool_src_dir)
    if(NOT _sm3dl_threadpool_src_dir AND DEFINED FETCHCONTENT_SOURCE_DIR_THREADPOOL)
        set(_sm3dl_threadpool_src_dir "${FETCHCONTENT_SOURCE_DIR_THREADPOOL}")
    endif()
    file(GENERATE
        OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/sm3dl_switch_prebuilt_targets.json"
        CONTENT "{\n  \"format\": \"sm3dl_switch_prebuilt_targets_v1\",\n  \"block_entry_hooks\": ${_sm3dl_prebuilt_beh},\n  \"lean_stats\": ${_sm3dl_prebuilt_lean},\n  \"kit_support_bundled\": true,\n  \"has_uam\": ${_sm3dl_prebuilt_has_uam},\n  \"uam_library\": \"${_sm3dl_prebuilt_uam_lib}\",\n  \"uam_include_dir\": \"${_sm3dl_prebuilt_uam_inc}\",\n  \"unwind_obj\": \"${_sm3dl_switch_unwind_obj}\",\n  \"asm_helpers_lib\": \"$<TARGET_FILE:sm3dl_switch_asm_helpers>\",\n  \"extra_objs\": [\"$<JOIN:$<TARGET_OBJECTS:sm3dl_switch_kit_entry_objs>,\", \">\"],\n  \"include_dirs\": {\n    \"nlohmann_json\": \"$<TARGET_PROPERTY:nlohmann_json::nlohmann_json,INTERFACE_INCLUDE_DIRECTORIES>\",\n    \"spdlog\": \"$<TARGET_PROPERTY:spdlog::spdlog,INTERFACE_INCLUDE_DIRECTORIES>\",\n    \"imgui\": \"$<TARGET_PROPERTY:ImGui,INTERFACE_INCLUDE_DIRECTORIES>\",\n    \"tinyxml2\": \"$<TARGET_PROPERTY:tinyxml2::tinyxml2,INTERFACE_INCLUDE_DIRECTORIES>\",\n    \"stb\": \"$<TARGET_PROPERTY:stb,INTERFACE_INCLUDE_DIRECTORIES>\",\n    \"libzip\": \"$<TARGET_PROPERTY:libzip::zip,INTERFACE_INCLUDE_DIRECTORIES>\",\n    \"threadpool\": \"${_sm3dl_threadpool_src_dir}/include\"\n  },\n  \"libraries\": [\n${_sm3dl_prebuilt_libs_json}\n  ]\n}\n")
    unset(_sm3dl_threadpool_src_dir)
    unset(_sm3dl_switch_prebuilt_targets)
    unset(_sm3dl_prebuilt_libs_json)
    unset(_sm3dl_ptgt)
    unset(_sm3dl_prebuilt_uam_lib)
    unset(_sm3dl_prebuilt_uam_inc)
    unset(_sm3dl_prebuilt_has_uam)
    unset(_sm3dl_prebuilt_beh)
    unset(_sm3dl_prebuilt_lean)
endif()
set_property(TARGET sm3dl_native_game PROPERTY FOLDER Tools)
