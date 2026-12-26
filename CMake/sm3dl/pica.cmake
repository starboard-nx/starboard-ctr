# PICA: the process image, the native PICA frontend, service, transfer, submission, composition, Vulkan plan
# and bridge, semantic trace, Azahar capture, shader packs and the AOT shader compiler, the PICA renderer and
# module host, and their tests and inventory tools.
# Included from the root CMakeLists.txt, in its scope.

if (NOT TARGET nlohmann_json::nlohmann_json)
    find_package(nlohmann_json REQUIRED)
endif()
add_library(sm3dl_native_a32_process_image STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_process_image.cpp
)
target_include_directories(sm3dl_native_a32_process_image PUBLIC
    tools/sm3dl/native_game_runtime
)
target_link_libraries(sm3dl_native_a32_process_image PUBLIC
    sm3dl_native_a32_process
    nlohmann_json::nlohmann_json
)
sm3dl_target_defaults(sm3dl_native_a32_process_image FOLDER Tools)

find_package(spdlog REQUIRED)

add_library(sm3dl_native_pica_frontend STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_draw_state.cpp
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_fragment_lighting_gen.cpp
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_fragment_shader_gen.cpp
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_frontend.cpp
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_proctex.cpp
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_program_descriptor.cpp
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_shader_gen.cpp
    tools/sm3dl/third_party/azahar_pica/video_core/shader/generator/glsl_shader_decompiler.cpp
)
target_include_directories(sm3dl_native_pica_frontend PUBLIC
    tools/sm3dl/native_pica_frontend
    tools/sm3dl/native_game_runtime
    tools/sm3dl/third_party/azahar_pica
    runtime/three_ds_recomp/include
)
target_link_libraries(sm3dl_native_pica_frontend PUBLIC
    ThreeDsRecomp::TevProgram
    sm3dl_renderer_fragment_lighting
    spdlog::spdlog
    nlohmann_json::nlohmann_json)
sm3dl_target_defaults(sm3dl_native_pica_frontend FOLDER Tools)

add_library(sm3dl_pica_service STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_pica_host.cpp
    tools/sm3dl/native_game_runtime/sm3dl_pica_memory.cpp
    tools/sm3dl/native_game_runtime/sm3dl_pica_service.cpp
)
target_include_directories(sm3dl_pica_service PUBLIC
    tools/sm3dl/native_game_runtime
)
target_link_libraries(sm3dl_pica_service PUBLIC
    sm3dl_module
    sm3dl_native_pica_submission
)
target_compile_options(sm3dl_pica_service PRIVATE
    "${WARNING_OVERRIDE}")
sm3dl_target_defaults(sm3dl_pica_service NO_WARNING_OVERRIDE FOLDER Tools)

add_executable(sm3dl_pica_service_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_pica_service_tests.cpp
)
target_link_libraries(sm3dl_pica_service_tests PRIVATE
    sm3dl_pica_service)
target_compile_options(sm3dl_pica_service_tests PRIVATE
    "${WARNING_OVERRIDE}")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    target_compile_definitions(sm3dl_pica_service_tests PRIVATE
        NOMINMAX)
    set_property(TARGET sm3dl_pica_service_tests PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_property(TARGET sm3dl_pica_service_tests PROPERTY FOLDER Tests)

add_executable(sm3dl_native_pica_frontend_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_frontend_tests.cpp
)
target_link_libraries(sm3dl_native_pica_frontend_tests PRIVATE
    sm3dl_native_pica_frontend)
sm3dl_target_defaults(sm3dl_native_pica_frontend_tests FOLDER Tests)

# CPU evaluator of PICA vertex programs (pica_vertex_program_cpu.h, header
# only): hand-assembled programs, no game data.
add_executable(sm3dl_pica_vertex_program_cpu_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_pica_frontend/pica_vertex_program_cpu_tests.cpp
)
target_include_directories(sm3dl_pica_vertex_program_cpu_tests PRIVATE
    tools/sm3dl/native_pica_frontend)
if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" AND NOT MSVC)
    # Match Darwin's IEEE-754 rounding so bit-exact fast-vs-reference output
    # checks do not diverge from AArch64 GCC FMA contraction.
    target_compile_options(sm3dl_pica_vertex_program_cpu_tests PRIVATE -ffp-contract=off)
endif()
sm3dl_target_defaults(sm3dl_pica_vertex_program_cpu_tests FOLDER Tests)

add_executable(sm3dl_pica_vertex_program_cpu_bench EXCLUDE_FROM_ALL
    tools/sm3dl/native_pica_frontend/pica_vertex_program_cpu_bench.cpp
)
target_include_directories(sm3dl_pica_vertex_program_cpu_bench PRIVATE
    tools/sm3dl/native_pica_frontend)
sm3dl_target_defaults(sm3dl_pica_vertex_program_cpu_bench FOLDER Tests)

add_executable(sm3dl_native_pica_program_descriptor_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_program_descriptor_tests.cpp
)
target_link_libraries(sm3dl_native_pica_program_descriptor_tests PRIVATE
    sm3dl_native_pica_frontend)
target_compile_options(sm3dl_native_pica_program_descriptor_tests PRIVATE
    "${WARNING_OVERRIDE}")
add_executable(sm3dl_native_pica_transferable_cache_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_transferable_cache.cpp
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_transferable_cache_tests.cpp)
add_executable(sm3dl_native_pica_cache_inventory EXCLUDE_FROM_ALL
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_transferable_cache.cpp
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_cache_inventory.cpp
    runtime/three_ds_recomp/src/fast/renderer3ds/pica_nri_shader_contract.cpp)
target_link_libraries(sm3dl_native_pica_cache_inventory PRIVATE sm3dl_native_pica_frontend)
# deko3d: GLSL 4.3 of the 4 parametric (uber) programs for the deko3d.pack
# (tools/sm3dl/deko3d_shader_pack.py --glsl).
add_executable(sm3dl_deko3d_register_glsl_dump EXCLUDE_FROM_ALL
    tools/sm3dl/deko3d_register_glsl_dump.cpp
    runtime/three_ds_recomp/src/fast/renderer3ds/pica_gl_shader_dialect.cpp
)
target_compile_features(sm3dl_deko3d_register_glsl_dump PRIVATE cxx_std_20)
target_link_libraries(sm3dl_deko3d_register_glsl_dump PRIVATE sm3dl_native_pica_frontend)

add_executable(sm3dl_deko3d_parametric_glsl_dump EXCLUDE_FROM_ALL
    tools/sm3dl/deko3d_parametric_glsl_dump.cpp
    runtime/three_ds_recomp/src/fast/renderer3ds/pica_gl_shader_dialect.cpp)
target_compile_features(sm3dl_deko3d_parametric_glsl_dump PRIVATE cxx_std_20)
target_link_libraries(sm3dl_deko3d_parametric_glsl_dump PRIVATE sm3dl_native_pica_frontend)
add_executable(sm3dl_native_pica_capture_inventory EXCLUDE_FROM_ALL
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_capture_inventory.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_vulkan_plan.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_vulkan_bridge.cpp
    tools/sm3dl/native_pica_frontend/sm3dl_native_vertex_binaries.cpp
    runtime/three_ds_recomp/src/fast/sm3dl/pica_pipeline_manifest.cpp
    runtime/three_ds_recomp/src/fast/sm3dl/pica_aot_shader_pack.cpp
    runtime/three_ds_recomp/src/fast/renderer3ds/pica_nri_shader_contract.cpp)
target_include_directories(sm3dl_native_pica_capture_inventory PRIVATE tools/sm3dl/native_game_runtime)
target_link_libraries(sm3dl_native_pica_capture_inventory PRIVATE
    sm3dl_native_pica_frontend sm3dl_native_pica_azahar_capture)
foreach(_cache_target sm3dl_native_pica_transferable_cache_tests sm3dl_native_pica_cache_inventory sm3dl_native_pica_capture_inventory)
    target_compile_options(${_cache_target} PRIVATE "${WARNING_OVERRIDE}")
    if(CMAKE_SYSTEM_NAME STREQUAL "Windows")
        target_compile_definitions(${_cache_target} PRIVATE NOMINMAX)
        set_property(TARGET ${_cache_target} PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    endif()
    set_property(TARGET ${_cache_target} PROPERTY FOLDER Tools)
endforeach()

if(SM3DL_ENABLE_VULKAN_RENDERER AND TARGET three_ds_recomp_shaderc)
    target_link_libraries(sm3dl_native_pica_program_descriptor_tests PRIVATE
        three_ds_recomp_shaderc)
    target_compile_definitions(sm3dl_native_pica_program_descriptor_tests PRIVATE
        SM3DL_NATIVE_PICA_TEST_SHADERC=1)
    if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
        add_custom_command(TARGET sm3dl_native_pica_program_descriptor_tests POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:three_ds_recomp_shaderc>
                    $<TARGET_FILE_DIR:sm3dl_native_pica_program_descriptor_tests>
            COMMENT "Deploying shaderc for native PICA descriptor tests")
    endif()
endif()
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    target_compile_definitions(sm3dl_native_pica_program_descriptor_tests PRIVATE
        NOMINMAX)
    set_property(TARGET sm3dl_native_pica_program_descriptor_tests PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_property(TARGET sm3dl_native_pica_program_descriptor_tests PROPERTY
    FOLDER Tests)

add_executable(sm3dl_native_pica_aot_shader_pack_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_aot_shader_pack_tests.cpp
    runtime/three_ds_recomp/src/fast/sm3dl/pica_aot_shader_pack.cpp
)
target_include_directories(sm3dl_native_pica_aot_shader_pack_tests PRIVATE
    runtime/three_ds_recomp/include)
target_link_libraries(sm3dl_native_pica_aot_shader_pack_tests PRIVATE
    nlohmann_json::nlohmann_json)
target_compile_options(sm3dl_native_pica_aot_shader_pack_tests PRIVATE
    "${WARNING_OVERRIDE}")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    target_compile_definitions(sm3dl_native_pica_aot_shader_pack_tests PRIVATE
        NOMINMAX)
    set_property(TARGET sm3dl_native_pica_aot_shader_pack_tests PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_property(TARGET sm3dl_native_pica_aot_shader_pack_tests PROPERTY
    FOLDER Tests)

add_executable(sm3dl_native_pica_pipeline_manifest EXCLUDE_FROM_ALL
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_pipeline_manifest.cpp
    runtime/three_ds_recomp/src/fast/sm3dl/pica_aot_shader_pack.cpp
    runtime/three_ds_recomp/src/fast/sm3dl/pica_pipeline_manifest.cpp
)
target_include_directories(sm3dl_native_pica_pipeline_manifest PRIVATE
    runtime/three_ds_recomp/include)
target_link_libraries(sm3dl_native_pica_pipeline_manifest PRIVATE
    nlohmann_json::nlohmann_json)
target_compile_options(sm3dl_native_pica_pipeline_manifest PRIVATE
    "${WARNING_OVERRIDE}")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    target_compile_definitions(sm3dl_native_pica_pipeline_manifest PRIVATE
        NOMINMAX)
    set_property(TARGET sm3dl_native_pica_pipeline_manifest PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_property(TARGET sm3dl_native_pica_pipeline_manifest PROPERTY FOLDER Tools)

add_library(sm3dl_native_pica_transfer STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_transfer.cpp
)
target_include_directories(sm3dl_native_pica_transfer PUBLIC
    tools/sm3dl/native_pica_frontend
)
target_link_libraries(sm3dl_native_pica_transfer PUBLIC
    sm3dl_native_a32_process
    sm3dl_renderer_contracts)
sm3dl_target_defaults(sm3dl_native_pica_transfer FOLDER Tools)

add_executable(sm3dl_native_pica_transfer_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_transfer_tests.cpp
)
target_link_libraries(sm3dl_native_pica_transfer_tests PRIVATE
    sm3dl_native_pica_transfer)
target_include_directories(sm3dl_native_pica_transfer_tests PRIVATE
    runtime/three_ds_recomp/include)
sm3dl_target_defaults(sm3dl_native_pica_transfer_tests FOLDER Tests)

add_library(sm3dl_native_pica_submission STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_submission.cpp
    tools/sm3dl/native_game_runtime/ctr_single_screen.cpp
    tools/sm3dl/native_game_runtime/ctr_single_screen_measure.cpp
    tools/sm3dl/native_game_runtime/ctr_single_screen_layout.cpp
    tools/sm3dl/native_game_runtime/ctr_widescreen_filter.cpp
    tools/sm3dl/native_game_runtime/ctr_widescreen_measure.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_a32_memory_view.cpp
)
target_include_directories(sm3dl_native_pica_submission PUBLIC
    tools/sm3dl/native_game_runtime
    tools/sm3dl/native_pica_frontend
)
target_link_libraries(sm3dl_native_pica_submission PUBLIC
    sm3dl_native_a32_process
    sm3dl_native_pica_transfer
    sm3dl_native_pica_frontend)
sm3dl_target_defaults(sm3dl_native_pica_submission FOLDER Tools)

# Single-screen presentation (ctr_single_screen.h): layout rules and placement
# math on synthetic rectangles, then the composer over a real submission queue
# and a synthetic two-screen frame. No game data.
add_executable(ctr_single_screen_layout_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/ctr_single_screen_layout_tests.cpp
    tools/sm3dl/native_game_runtime/ctr_single_screen_layout.cpp
)
target_include_directories(ctr_single_screen_layout_tests PRIVATE
    tools/sm3dl/native_game_runtime)
sm3dl_target_defaults(ctr_single_screen_layout_tests FOLDER Tests)

add_executable(ctr_docked_touch_nav_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/ctr_docked_touch_nav_tests.cpp
    tools/sm3dl/native_game_runtime/ctr_single_screen_layout.cpp
)
target_compile_features(ctr_docked_touch_nav_tests PRIVATE cxx_std_20)
target_include_directories(ctr_docked_touch_nav_tests PRIVATE
    tools/sm3dl/native_game_runtime
    tools/three_ds/input)
sm3dl_target_defaults(ctr_docked_touch_nav_tests FOLDER Tests)

add_executable(ctr_single_screen_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/ctr_single_screen_tests.cpp
)
target_link_libraries(ctr_single_screen_tests PRIVATE
    sm3dl_native_pica_submission
    sm3dl_native_pica_vulkan_plan)
sm3dl_target_defaults(ctr_single_screen_tests FOLDER Tests)

add_executable(sm3dl_native_pica_submission_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_submission_tests.cpp
)
target_link_libraries(sm3dl_native_pica_submission_tests PRIVATE
    sm3dl_native_pica_submission)
sm3dl_target_defaults(sm3dl_native_pica_submission_tests FOLDER Tests)

add_library(sm3dl_native_pica_composition STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_composition.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_a32_light_selection.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_static_emitters.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_room_shadow_shell.cpp
)
target_include_directories(sm3dl_native_pica_composition PUBLIC
    tools/sm3dl/native_game_runtime
    tools/sm3dl/native_pica_frontend
)
target_link_libraries(sm3dl_native_pica_composition PUBLIC
    sm3dl_native_a32_process
    sm3dl_native_pica_frontend
    nlohmann_json::nlohmann_json
    ThreeDsRecomp::Renderer3dsPicaCore)
target_compile_options(sm3dl_native_pica_composition PRIVATE
    "${WARNING_OVERRIDE}")
sm3dl_target_defaults(sm3dl_native_pica_composition NO_WARNING_OVERRIDE FOLDER Tools)

add_library(sm3dl_native_pica_vulkan_plan STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_vulkan_plan.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_visual_frame.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_visual_frame_accumulator.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_deferred_plan.cpp
)
target_include_directories(sm3dl_native_pica_vulkan_plan PUBLIC
    tools/sm3dl/native_game_runtime
    tools/sm3dl/native_pica_frontend
)
target_link_libraries(sm3dl_native_pica_vulkan_plan PUBLIC
    sm3dl_native_pica_submission sm3dl_renderer_texture_decode)
sm3dl_target_defaults(sm3dl_native_pica_vulkan_plan FOLDER Tools)

add_executable(sm3dl_native_pica_deferred_plan_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_deferred_plan_tests.cpp
)
target_link_libraries(sm3dl_native_pica_deferred_plan_tests PRIVATE
    sm3dl_native_pica_vulkan_plan)
sm3dl_target_defaults(sm3dl_native_pica_deferred_plan_tests FOLDER Tests)

# Texture decode ahead of the render thread (pica_texture_predecode.h).
add_executable(sm3dl_pica_texture_predecode_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_pica_texture_predecode_tests.cpp)
target_link_libraries(sm3dl_pica_texture_predecode_tests PRIVATE
    sm3dl_renderer_texture_decode)
sm3dl_target_defaults(sm3dl_pica_texture_predecode_tests FOLDER Tests)

# ETC1 uploaded compressed as ETC2 (pica_etc1_transcode.h).
add_executable(sm3dl_pica_etc1_transcode_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_pica_etc1_transcode_tests.cpp)
target_link_libraries(sm3dl_pica_etc1_transcode_tests PRIVATE
    sm3dl_renderer_texture_decode)
sm3dl_target_defaults(sm3dl_pica_etc1_transcode_tests FOLDER Tests)

# Built-in 2D UI & artwork upscaling (pica_ui_upscale.h).
add_executable(sm3dl_pica_ui_upscale_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_pica_ui_upscale_tests.cpp)
target_link_libraries(sm3dl_pica_ui_upscale_tests PRIVATE
    sm3dl_renderer_contracts)
sm3dl_target_defaults(sm3dl_pica_ui_upscale_tests FOLDER Tests)

# Debug menu (L3+R3) of the console build (debug_menu.h).
add_executable(sm3dl_native_settings_menu_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_settings_menu_tests.cpp
    tools/sm3dl/native_game_runtime/starboard_ui_i18n.cpp)
sm3dl_target_defaults(sm3dl_native_settings_menu_tests FOLDER Tests)

# The right-eye draw list switch (ctr_right_eye_skip.h).
add_executable(ctr_right_eye_skip_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/ctr_right_eye_skip_tests.cpp)
sm3dl_target_defaults(ctr_right_eye_skip_tests FOLDER Tests)

# The 16:9 widescreen CPU frustum hook (ctr_widescreen_frustum.h).
add_executable(ctr_widescreen_frustum_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/ctr_widescreen_frustum_tests.cpp)
target_compile_features(ctr_widescreen_frustum_tests PRIVATE cxx_std_20)
if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" AND NOT MSVC)
    target_compile_options(ctr_widescreen_frustum_tests PRIVATE -ffp-contract=off)
endif()
sm3dl_target_defaults(ctr_widescreen_frustum_tests NO_WARNING_OVERRIDE FOLDER Tests)

add_executable(ctr_gateway_cheats_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/ctr_gateway_cheats_tests.cpp)
target_compile_features(ctr_gateway_cheats_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(ctr_gateway_cheats_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Co-op primitives (starboard_coop.h): ports, scopes, call chains, slot
# patches, shared camera and lockstep. Header-only and game-free.
add_executable(starboard_coop_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/starboard_coop_tests.cpp)
target_compile_features(starboard_coop_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(starboard_coop_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Extra controller ports for couch co-op (starboard_coop_input.h): seating,
# circle pad direction bits and the state the title reads. SDL-free.
add_executable(starboard_coop_input_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/starboard_coop_input_tests.cpp)
target_compile_features(starboard_coop_input_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(starboard_coop_input_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Game font decoder (BCFNT / BFFNT and hash-only SARC @largest-font lookup).
add_executable(ctr_game_font_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/ctr_game_font_tests.cpp
    tools/sm3dl/native_game_runtime/ctr_game_font.cpp)
target_compile_features(ctr_game_font_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(ctr_game_font_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Layout image decoder (FLIM: icons and interface art in layout archives).
add_executable(ctr_layout_image_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/ctr_layout_image_tests.cpp
    tools/sm3dl/native_game_runtime/ctr_layout_image.cpp)
target_compile_features(ctr_layout_image_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(ctr_layout_image_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Title overlay input helpers (starboard_title_overlay.h).
add_executable(starboard_title_overlay_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/starboard_title_overlay_tests.cpp)
target_compile_features(starboard_title_overlay_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(starboard_title_overlay_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Shared build-signature verification, vtable patching, and config-default seeding.
add_executable(starboard_build_signature_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/starboard_build_signature_tests.cpp)
target_compile_features(starboard_build_signature_tests PRIVATE cxx_std_20)
sm3dl_target_defaults(starboard_build_signature_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Shared title UI i18n lookup and lock-free guest snapshot/SPSC action channels.
add_executable(starboard_shared_primitives_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/starboard_shared_primitives_tests.cpp)
target_compile_features(starboard_shared_primitives_tests PRIVATE cxx_std_20)
if (UNIX AND NOT APPLE AND NOT CMAKE_CROSSCOMPILING)
    target_link_libraries(starboard_shared_primitives_tests PRIVATE pthread)
endif()
sm3dl_target_defaults(starboard_shared_primitives_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Developer diagnostics: one-shot UI draw dumper (ctr_ui_draw_dumper.h) and
# live HUD tuning INI overrides (ctr_hud_tune.h).
add_executable(ctr_dev_diagnostics_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/ctr_dev_diagnostics_tests.cpp)
target_compile_features(ctr_dev_diagnostics_tests PRIVATE cxx_std_20)
target_include_directories(ctr_dev_diagnostics_tests PRIVATE
    tools/sm3dl/native_game_runtime)
sm3dl_target_defaults(ctr_dev_diagnostics_tests NO_WARNING_OVERRIDE FOLDER Tests)

add_executable(sm3dl_debug_menu_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_debug_menu_tests.cpp)
target_link_libraries(sm3dl_debug_menu_tests PRIVATE sm3dl_renderer_contracts)
sm3dl_target_defaults(sm3dl_debug_menu_tests FOLDER Tests)

# Reduced in-between path under the session's threads (run with ASan/TSan).
add_executable(sm3dl_native_reduced_replay_stress_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_reduced_replay_stress_tests.cpp
)
target_link_libraries(sm3dl_native_reduced_replay_stress_tests PRIVATE
    sm3dl_native_pica_vulkan_plan)
sm3dl_target_defaults(sm3dl_native_reduced_replay_stress_tests FOLDER Tests)

add_executable(sm3dl_native_pica_deferred_plan_soak_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_deferred_plan_soak_tests.cpp
)
target_link_libraries(sm3dl_native_pica_deferred_plan_soak_tests PRIVATE
    sm3dl_native_pica_vulkan_plan)
sm3dl_target_defaults(sm3dl_native_pica_deferred_plan_soak_tests FOLDER Tests)

# config/offload_*: capture, in-place placeholders and frame closing against
# the previous paths on random inputs, the perf.txt line writer (run with
# ASan and TSan too; --bench for the game-thread cost per draw).
add_executable(sm3dl_native_offload_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_offload_tests.cpp
)
target_link_libraries(sm3dl_native_offload_tests PRIVATE
    sm3dl_native_pica_vulkan_plan)
sm3dl_target_defaults(sm3dl_native_offload_tests FOLDER Tests)

add_executable(sm3dl_native_pica_visual_frame_soak_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_visual_frame_soak_tests.cpp
)
target_link_libraries(sm3dl_native_pica_visual_frame_soak_tests PRIVATE
    sm3dl_native_pica_vulkan_plan)
sm3dl_target_defaults(sm3dl_native_pica_visual_frame_soak_tests FOLDER Tests)

# Visual-frame matching/sampling against a frozen copy of the previous code
# (run with ASan and TSan too; --bench for the cost per guest frame).
add_executable(sm3dl_native_pica_visual_frame_equivalence_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_visual_frame_equivalence_tests.cpp
)
target_link_libraries(sm3dl_native_pica_visual_frame_equivalence_tests PRIVATE
    sm3dl_native_pica_vulkan_plan)
sm3dl_target_defaults(sm3dl_native_pica_visual_frame_equivalence_tests FOLDER Tests)

# fps60: draws in only one of two guest frames (culling while the camera
# turns fast) must not flicker in the step or in-between frame.
add_executable(sm3dl_native_pica_visual_cull_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_visual_cull_tests.cpp
)
target_link_libraries(sm3dl_native_pica_visual_cull_tests PRIVATE
    sm3dl_native_pica_vulkan_plan)
sm3dl_target_defaults(sm3dl_native_pica_visual_cull_tests FOLDER Tests)

# fps60: which draws blend between two steps (weak pairs) and the lead mode.
add_executable(sm3dl_native_pica_weak_pairs_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_weak_pairs_tests.cpp
)
target_link_libraries(sm3dl_native_pica_weak_pairs_tests PRIVATE
    sm3dl_native_pica_vulkan_plan)
sm3dl_target_defaults(sm3dl_native_pica_weak_pairs_tests FOLDER Tests)

add_executable(sm3dl_native_pica_vulkan_plan_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_vulkan_plan_tests.cpp
)
target_link_libraries(sm3dl_native_pica_vulkan_plan_tests PRIVATE
    sm3dl_native_pica_vulkan_plan)
sm3dl_target_defaults(sm3dl_native_pica_vulkan_plan_tests FOLDER Tests)

add_library(sm3dl_native_pica_semantic_trace STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_semantic_trace.cpp
)
target_include_directories(sm3dl_native_pica_semantic_trace PUBLIC
    tools/sm3dl/native_game_runtime
    tools/sm3dl/native_pica_frontend
)
target_link_libraries(sm3dl_native_pica_semantic_trace PUBLIC
    sm3dl_native_pica_vulkan_plan
    nlohmann_json::nlohmann_json)
target_compile_options(sm3dl_native_pica_semantic_trace PRIVATE
    "${WARNING_OVERRIDE}")
sm3dl_target_defaults(sm3dl_native_pica_semantic_trace NO_WARNING_OVERRIDE FOLDER Tools)

add_executable(sm3dl_native_pica_semantic_trace_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_semantic_trace_tests.cpp
)
target_link_libraries(sm3dl_native_pica_semantic_trace_tests PRIVATE
    sm3dl_native_pica_semantic_trace)
target_compile_options(sm3dl_native_pica_semantic_trace_tests PRIVATE
    "${WARNING_OVERRIDE}")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    target_compile_definitions(sm3dl_native_pica_semantic_trace_tests PRIVATE
        NOMINMAX)
    set_property(TARGET sm3dl_native_pica_semantic_trace_tests PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_property(TARGET sm3dl_native_pica_semantic_trace_tests PROPERTY FOLDER Tests)

add_executable(sm3dl_native_pica_trace_inventory EXCLUDE_FROM_ALL
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_trace_inventory.cpp
)
target_link_libraries(sm3dl_native_pica_trace_inventory PRIVATE
    nlohmann_json::nlohmann_json)
target_compile_options(sm3dl_native_pica_trace_inventory PRIVATE
    "${WARNING_OVERRIDE}")
sm3dl_target_defaults(sm3dl_native_pica_trace_inventory NO_WARNING_OVERRIDE FOLDER Tools)

add_library(sm3dl_native_pica_azahar_capture STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_azahar_capture.cpp
)
target_include_directories(sm3dl_native_pica_azahar_capture PUBLIC
    tools/sm3dl/native_pica_frontend
)
target_link_libraries(sm3dl_native_pica_azahar_capture PUBLIC
    sm3dl_native_pica_frontend
    nlohmann_json::nlohmann_json)
target_compile_options(sm3dl_native_pica_azahar_capture PRIVATE
    "${WARNING_OVERRIDE}")
sm3dl_target_defaults(sm3dl_native_pica_azahar_capture NO_WARNING_OVERRIDE FOLDER Tools)

add_executable(sm3dl_native_pica_azahar_capture_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_azahar_capture_tests.cpp
)
target_link_libraries(sm3dl_native_pica_azahar_capture_tests PRIVATE
    sm3dl_native_pica_azahar_capture)
target_compile_options(sm3dl_native_pica_azahar_capture_tests PRIVATE
    "${WARNING_OVERRIDE}")
sm3dl_target_defaults(sm3dl_native_pica_azahar_capture_tests NO_WARNING_OVERRIDE FOLDER Tests)

add_executable(sm3dl_native_pica_azahar_corpus_validator EXCLUDE_FROM_ALL
    tools/sm3dl/native_pica_frontend/sm3dl_native_pica_azahar_corpus_validator.cpp
)
target_link_libraries(sm3dl_native_pica_azahar_corpus_validator PRIVATE
    sm3dl_native_pica_azahar_capture)
target_compile_options(sm3dl_native_pica_azahar_corpus_validator PRIVATE
    "${WARNING_OVERRIDE}")
if(SM3DL_ENABLE_VULKAN_RENDERER AND TARGET three_ds_recomp_shaderc)
    target_link_libraries(sm3dl_native_pica_azahar_corpus_validator PRIVATE
        three_ds_recomp_shaderc)
    target_compile_definitions(sm3dl_native_pica_azahar_corpus_validator PRIVATE
        SM3DL_NATIVE_PICA_CORPUS_SHADERC=1)
    if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
        add_custom_command(TARGET sm3dl_native_pica_azahar_corpus_validator POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:three_ds_recomp_shaderc>
                    $<TARGET_FILE_DIR:sm3dl_native_pica_azahar_corpus_validator>
            COMMENT "Deploying shaderc for Azahar PICA corpus validation")
    endif()
endif()
sm3dl_target_defaults(sm3dl_native_pica_azahar_corpus_validator NO_WARNING_OVERRIDE FOLDER Tools)

if(SM3DL_ENABLE_VULKAN_RENDERER AND TARGET three_ds_recomp_shaderc)
    add_executable(sm3dl_native_pica_aot_compiler EXCLUDE_FROM_ALL
        tools/sm3dl/native_pica_frontend/sm3dl_native_pica_aot_compiler.cpp
        runtime/three_ds_recomp/src/fast/sm3dl/pica_aot_shader_pack.cpp
    )
    include(runtime/three_ds_recomp/cmake/pass_shader_sources.cmake)
    sm3dl_add_pass_shader_sources(sm3dl_native_pica_aot_compiler)
    target_include_directories(sm3dl_native_pica_aot_compiler PRIVATE
        runtime/three_ds_recomp/include)
    target_link_libraries(sm3dl_native_pica_aot_compiler PRIVATE
        nlohmann_json::nlohmann_json
        three_ds_recomp_shaderc ${CMAKE_DL_LIBS})
    target_compile_options(sm3dl_native_pica_aot_compiler PRIVATE
        "${WARNING_OVERRIDE}")
    if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
        target_compile_definitions(sm3dl_native_pica_aot_compiler PRIVATE
            NOMINMAX)
        set_property(TARGET sm3dl_native_pica_aot_compiler PROPERTY
            MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
        add_custom_command(TARGET sm3dl_native_pica_aot_compiler POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:three_ds_recomp_shaderc>
                    $<TARGET_FILE_DIR:sm3dl_native_pica_aot_compiler>
            COMMENT "Deploying shaderc for PICA AOT compiler")
    endif()
    set_property(TARGET sm3dl_native_pica_aot_compiler PROPERTY FOLDER Tools)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set_property(TARGET sm3dl_native_pica_aot_compiler APPEND PROPERTY BUILD_RPATH "$ORIGIN")
        set_property(TARGET sm3dl_native_pica_aot_compiler PROPERTY INSTALL_RPATH "$ORIGIN")
    endif()

    set(SM3DL_PICA_HOST_AOT_COMPILER "" CACHE FILEPATH
        "Host-native PICA shader compiler for cross-compilation")
    if(NOT CMAKE_CROSSCOMPILING OR SM3DL_PICA_HOST_AOT_COMPILER)
    if(CMAKE_CROSSCOMPILING)
        set(_sm3dl_shader_compiler "${SM3DL_PICA_HOST_AOT_COMPILER}")
    else()
        set(_sm3dl_shader_compiler sm3dl_native_pica_aot_compiler)
    endif()
    set(SM3DL_PICA_DEFAULT_SHADER_INVENTORY
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/sm3dl/native_pica_frontend/profiles/sm3dl_pica_default_pipeline.json")
    set(SM3DL_PICA_DEFAULT_SHADER_PACK
        "${CMAKE_CURRENT_BINARY_DIR}/sm3dl_pica_default.o3ps")
    set(SM3DL_PICA_DEFAULT_SHADER_MANIFEST
        "${CMAKE_CURRENT_BINARY_DIR}/sm3dl_pica_default_manifest.json")
    add_custom_command(
        OUTPUT
            "${SM3DL_PICA_DEFAULT_SHADER_PACK}"
            "${SM3DL_PICA_DEFAULT_SHADER_MANIFEST}"
        COMMAND ${_sm3dl_shader_compiler}
            --inventory "${SM3DL_PICA_DEFAULT_SHADER_INVENTORY}"
            --pack "${SM3DL_PICA_DEFAULT_SHADER_PACK}"
            --manifest "${SM3DL_PICA_DEFAULT_SHADER_MANIFEST}"
        DEPENDS
            ${_sm3dl_shader_compiler}
            "${SM3DL_PICA_DEFAULT_SHADER_INVENTORY}"
        COMMENT "Compiling the baseline SM3DL PICA shader corpus AOT"
        VERBATIM)
    add_custom_target(sm3dl_native_pica_default_pack
        DEPENDS
            "${SM3DL_PICA_DEFAULT_SHADER_PACK}"
            "${SM3DL_PICA_DEFAULT_SHADER_MANIFEST}")
    set_property(TARGET sm3dl_native_pica_default_pack PROPERTY FOLDER Tools)
    unset(_sm3dl_shader_compiler)
    else()
        message(STATUS "Cross-build: using runtime shaderc; set SM3DL_PICA_HOST_AOT_COMPILER for a precompiled shader pack")
    endif()
endif()

add_library(sm3dl_native_pica_vulkan_bridge STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_presentation_scheduler.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_visual_savestate.cpp
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_vulkan_bridge.cpp
    tools/sm3dl/native_pica_frontend/sm3dl_native_vertex_binaries.cpp
)
target_include_directories(sm3dl_native_pica_vulkan_bridge PUBLIC
    tools/sm3dl/native_game_runtime
)
target_link_libraries(sm3dl_native_pica_vulkan_bridge PUBLIC
    sm3dl_native_pica_vulkan_plan
    sm3dl_renderer_contracts)
sm3dl_target_defaults(sm3dl_native_pica_vulkan_bridge FOLDER Tools)

add_executable(sm3dl_pica_draw_plan_bench EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_pica_draw_plan_bench.cpp
)
target_link_libraries(sm3dl_pica_draw_plan_bench PRIVATE
    sm3dl_native_pica_vulkan_bridge)
sm3dl_target_defaults(sm3dl_pica_draw_plan_bench FOLDER Tools)
if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING)
    target_compile_options(sm3dl_pica_draw_plan_bench PRIVATE -g1 -fno-pie)
    target_link_options(sm3dl_pica_draw_plan_bench PRIVATE -no-pie)
endif()

add_executable(sm3dl_pica_draw_copy_equivalence_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_pica_draw_copy_equivalence_tests.cpp
)
target_link_libraries(sm3dl_pica_draw_copy_equivalence_tests PRIVATE
    sm3dl_native_pica_vulkan_bridge)
sm3dl_target_defaults(sm3dl_pica_draw_copy_equivalence_tests FOLDER Tests)

add_library(sm3dl_pica_renderer STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_pica_batch.cpp
    tools/sm3dl/native_game_runtime/sm3dl_pica_renderer.cpp
)
target_include_directories(sm3dl_pica_renderer PUBLIC
    tools/sm3dl/native_game_runtime
)
target_link_libraries(sm3dl_pica_renderer PUBLIC
    sm3dl_pica_service
    sm3dl_native_pica_vulkan_bridge)
target_compile_options(sm3dl_pica_renderer PRIVATE
    "${WARNING_OVERRIDE}")
sm3dl_target_defaults(sm3dl_pica_renderer NO_WARNING_OVERRIDE FOLDER Tools)

add_library(sm3dl_forge_content_filesystem STATIC EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_forge_content_filesystem.cpp)
target_include_directories(sm3dl_forge_content_filesystem PUBLIC
    tools/sm3dl/native_game_runtime)
target_link_libraries(sm3dl_forge_content_filesystem PUBLIC
    sm3dl_module
    nlohmann_json::nlohmann_json)
target_compile_options(sm3dl_forge_content_filesystem PRIVATE
    "${WARNING_OVERRIDE}")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    target_compile_definitions(sm3dl_forge_content_filesystem PRIVATE
        NOMINMAX)
    set_property(TARGET sm3dl_forge_content_filesystem PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_property(TARGET sm3dl_forge_content_filesystem PROPERTY FOLDER Tools)

add_executable(sm3dl_pica_batch_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_pica_batch_tests.cpp
)
target_link_libraries(sm3dl_pica_batch_tests PRIVATE
    sm3dl_pica_renderer)
target_compile_options(sm3dl_pica_batch_tests PRIVATE
    "${WARNING_OVERRIDE}")
sm3dl_target_defaults(sm3dl_pica_batch_tests NO_WARNING_OVERRIDE FOLDER Tests)

add_executable(sm3dl_pica_renderer_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_pica_renderer_tests.cpp
)
target_link_libraries(sm3dl_pica_renderer_tests PRIVATE
    sm3dl_pica_renderer)
target_compile_options(sm3dl_pica_renderer_tests PRIVATE
    "${WARNING_OVERRIDE}")
sm3dl_target_defaults(sm3dl_pica_renderer_tests NO_WARNING_OVERRIDE FOLDER Tests)

# Developer vertical for a private Forge-produced title module. The host is
# deliberately independent of sm3dl_game_module: public runtime builds do not
# link any user-derived title image and load it only through the stable ABI.
add_executable(sm3dl_module_host EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_audio_player_backend.cpp
    tools/sm3dl/native_game_runtime/sm3dl_input_backend.cpp
    tools/sm3dl/native_game_runtime/sm3dl_runtime_layout.cpp
    tools/sm3dl/native_game_runtime/sm3dl_module_host.cpp)
target_link_libraries(sm3dl_module_host PRIVATE
    sm3dl_native_application_host
    sm3dl_native_a32_input
    sm3dl_pica_renderer
    sm3dl_module
    sm3dl_forge_content_filesystem)
target_compile_options(sm3dl_module_host PRIVATE
    "${WARNING_OVERRIDE}")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    target_compile_definitions(sm3dl_module_host PRIVATE NOMINMAX)
    set_property(TARGET sm3dl_module_host PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    find_package(SDL2 CONFIG REQUIRED)
    if (TARGET SDL2::SDL2)
        get_target_property(_sm3dl_sdl2_type SDL2::SDL2 TYPE)
        if (_sm3dl_sdl2_type STREQUAL "SHARED_LIBRARY")
            add_custom_command(TARGET sm3dl_module_host POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_FILE:SDL2::SDL2>
                        $<TARGET_FILE_DIR:sm3dl_module_host>
                COMMENT "Deploying SDL2 for sm3dl_module_host")
        endif()
        unset(_sm3dl_sdl2_type)
    endif()
endif()
set_property(TARGET sm3dl_module_host PROPERTY FOLDER Tools)
set_property(TARGET sm3dl_module_host PROPERTY OUTPUT_NAME Sm3dlModuleDiagnostic)

add_executable(sm3dl_runtime_layout_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_runtime_layout.cpp
    tools/sm3dl/native_game_runtime/sm3dl_runtime_layout_tests.cpp)
target_include_directories(sm3dl_runtime_layout_tests PRIVATE
    tools/sm3dl/native_game_runtime)
target_link_libraries(sm3dl_runtime_layout_tests PRIVATE
    nlohmann_json::nlohmann_json)
target_compile_options(sm3dl_runtime_layout_tests PRIVATE
    "${WARNING_OVERRIDE}")
sm3dl_target_defaults(sm3dl_runtime_layout_tests NO_WARNING_OVERRIDE FOLDER Tests)

add_executable(sm3dl_native_pica_vulkan_bridge_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_vulkan_bridge_tests.cpp
)

add_executable(sm3dl_native_pica_visual_savestate_tests EXCLUDE_FROM_ALL
    tools/sm3dl/native_game_runtime/sm3dl_native_pica_visual_savestate_tests.cpp
)
target_link_libraries(sm3dl_native_pica_visual_savestate_tests PRIVATE
    sm3dl_native_pica_vulkan_bridge)
target_compile_options(sm3dl_native_pica_visual_savestate_tests PRIVATE
    "${WARNING_OVERRIDE}")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    set_property(TARGET sm3dl_native_pica_visual_savestate_tests PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_property(TARGET sm3dl_native_pica_visual_savestate_tests PROPERTY
    FOLDER Tests)
target_link_libraries(sm3dl_native_pica_vulkan_bridge_tests PRIVATE
    sm3dl_native_pica_vulkan_bridge)
target_compile_options(sm3dl_native_pica_vulkan_bridge_tests PRIVATE
    "${WARNING_OVERRIDE}")
if (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    target_compile_definitions(sm3dl_native_pica_vulkan_bridge_tests PRIVATE
        NOMINMAX)
    set_property(TARGET sm3dl_native_pica_vulkan_bridge_tests PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_property(TARGET sm3dl_native_pica_vulkan_bridge_tests PROPERTY FOLDER Tests)
