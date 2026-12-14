#=================== Top-Level ===================
file(GLOB Source_Files__TopLevel RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cpp")

source_group("" FILES ${Source_Files__TopLevel})
target_sources(three_ds_recomp_runtime PRIVATE ${Source_Files__TopLevel})

#=================== Debug ===================

file(GLOB Source_Files__Debug RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "debug/*.cpp")

source_group("debug" FILES ${Source_Files__Debug})
target_sources(three_ds_recomp_runtime PRIVATE ${Source_Files__Debug})

#=================== Resource ===================

file(GLOB Source_Files__Resource__Types RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "resource/type/*.h" "resource/type/*.cpp")
source_group("resource/type" FILES ${Source_Files__Resource__Types})

file(GLOB Source_Files__Resource__Factories RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "resource/factory/*.h" "resource/factory/*.cpp")
source_group("resource/factory" FILES ${Source_Files__Resource__Factories})

target_sources(three_ds_recomp_runtime PRIVATE ${Source_Files__Resource} ${Source_Files__Resource__Types} ${Source_Files__Resource__Factories} ${Source_Files__Resource__Archive})

#=================== Graphic ===================

file(GLOB Source_Files__Graphic CONFIGURE_DEPENDS
    RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "backends/*.cpp")

if (NOT CMAKE_SYSTEM_NAME STREQUAL "Windows")
    list(FILTER Source_Files__Graphic EXCLUDE REGEX
        "^backends/(gfx_dxgi|gfx_direct3d).*")
endif()

if (NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
    list(FILTER Source_Files__Graphic EXCLUDE REGEX "^backends/gfx_metal.*")
endif()

if (CMAKE_SYSTEM_NAME STREQUAL "iOS")
    list(FILTER Source_Files__Graphic EXCLUDE REGEX "^backends/gfx_opengl.*")
endif()

if(NOT THREE_DS_RECOMP_ENABLE_VULKAN)
    list(FILTER Source_Files__Graphic EXCLUDE REGEX
        "^backends/(gfx_vulkan|sm3dl_vulkan_(gpu_profiler|validation)).*")
endif()

source_group("graphic" FILES ${Source_Files__Graphic})
target_sources(three_ds_recomp_runtime PRIVATE ${Source_Files__Graphic})

#=================== Reusable renderer extension core ===================

if(CMAKE_SYSTEM_NAME STREQUAL "NintendoSwitch" AND NOT THREE_DS_RECOMP_ENABLE_VULKAN)
    set(Source_Files__RendererExtensions
        renderer/cache_file.cpp
    )
else()
    set(Source_Files__RendererExtensions
        renderer/cache_file.cpp
        renderer/gtao_shader.cpp
        renderer/spirv_cache.cpp
        renderer/pipeline_preparation_job.cpp
        renderer/extension_resource_allocation.cpp
        renderer/extension_resource_binding.cpp
        renderer/extension_resource_graph.cpp
        renderer/extension_scene_publication.cpp
        renderer/extension_schedule.cpp
    )
endif()
add_library(renderer_extension_core STATIC
    ${Source_Files__RendererExtensions})
add_library(ThreeDsRecomp::RendererExtensionCore ALIAS
    renderer_extension_core)
set_property(TARGET renderer_extension_core PROPERTY CXX_STANDARD 20)
target_include_directories(renderer_extension_core PUBLIC ${INCLUDE_DIR})
if(MSVC)
    target_compile_definitions(renderer_extension_core PRIVATE NOMINMAX)
    target_compile_options(renderer_extension_core PRIVATE /utf-8)
endif()
source_group("renderer" FILES ${Source_Files__RendererExtensions})

#=================== Reusable 3DS/PICA renderer core ===================

if(CMAKE_SYSTEM_NAME STREQUAL "NintendoSwitch" AND NOT THREE_DS_RECOMP_ENABLE_VULKAN)
    set(Source_Files__Renderer3dsPica
        renderer3ds/pica_composition_schedule.cpp
        renderer3ds/pica_gl_shader_dialect.cpp
        renderer3ds/pica_surface_emission.cpp
        renderer3ds/room_shadow_shell.cpp
        renderer3ds/virtual_shadow_map.cpp
    )
else()
    set(Source_Files__Renderer3dsPica
        renderer3ds/pica_composition_schedule.cpp
        renderer3ds/pica_display_composition.cpp
        renderer3ds/pica_extension_schedule.cpp
        renderer3ds/pica_geometry_provider_authorization.cpp
        renderer3ds/pica_gl_shader_dialect.cpp
        renderer3ds/pica_scene_capabilities.cpp
        renderer3ds/pica_semantic_scene_view.cpp
        renderer3ds/pica_vertex_surface.cpp
        renderer3ds/pica_surface_lighting.cpp
        renderer3ds/pica_surface_emission.cpp
        renderer3ds/pica_pbr_shading.cpp
        renderer3ds/pica_pbr_seams.cpp
        renderer3ds/pica_pbr_seam_shader.cpp
        renderer3ds/room_shadow_shell.cpp
        renderer3ds/virtual_shadow_map.cpp
        renderer3ds/point_shadow_map.cpp
        renderer3ds/pica_shadow_geometry.cpp
        renderer3ds/pica_gi_geometry.cpp
    )
endif()
add_library(renderer_3ds_pica_core STATIC
    ${Source_Files__Renderer3dsPica})
add_library(ThreeDsRecomp::Renderer3dsPicaCore ALIAS
    renderer_3ds_pica_core)
set_property(TARGET renderer_3ds_pica_core PROPERTY CXX_STANDARD 20)
target_include_directories(renderer_3ds_pica_core PUBLIC ${INCLUDE_DIR})
target_link_libraries(renderer_3ds_pica_core PUBLIC
    ThreeDsRecomp::TevProgram
    ThreeDsRecomp::RendererExtensionCore)
get_target_property(renderer_3ds_pica_core_direct_links
    renderer_3ds_pica_core LINK_LIBRARIES)
foreach(renderer_3ds_pica_core_direct_link
        IN LISTS renderer_3ds_pica_core_direct_links)
    string(TOLOWER "${renderer_3ds_pica_core_direct_link}"
        renderer_3ds_pica_core_direct_link_lower)
    if(renderer_3ds_pica_core_direct_link STREQUAL "three_ds_recomp_runtime" OR
       renderer_3ds_pica_core_direct_link_lower MATCHES "sm3dl")
        message(FATAL_ERROR
            "renderer_3ds_pica_core must not link a title-specific or monolithic target: ${renderer_3ds_pica_core_direct_link}")
    endif()
endforeach()
if(MSVC)
    target_compile_definitions(renderer_3ds_pica_core PRIVATE NOMINMAX)
    target_compile_options(renderer_3ds_pica_core PRIVATE /utf-8)
endif()
source_group("renderer3ds" FILES ${Source_Files__Renderer3dsPica})

#=================== Reusable 3DS/PICA NRI execution ===================

if(THREE_DS_RECOMP_ENABLE_VULKAN)
    set(Source_Files__Renderer3dsNriPica
        renderer3ds/nri_pica_pipeline_bridge.cpp
        renderer3ds/pica_preparation_queue.cpp
        renderer3ds/vulkan_pipeline_cache_store.cpp
        renderer3ds/nri_pica_upload_arena.cpp
        renderer3ds/pica_nri_shader_contract.cpp
        renderer3ds/pica_nri_upload.cpp
        renderer3ds/pica_surface_lighting_pass.cpp
    )
    add_library(renderer_3ds_nri_pica_execution STATIC
        ${Source_Files__Renderer3dsNriPica})
    add_library(ThreeDsRecomp::Renderer3dsNriPicaExecution ALIAS
        renderer_3ds_nri_pica_execution)
    set_property(TARGET renderer_3ds_nri_pica_execution
        PROPERTY CXX_STANDARD 20)
    target_include_directories(renderer_3ds_nri_pica_execution
        PUBLIC ${INCLUDE_DIR})
    target_compile_definitions(renderer_3ds_nri_pica_execution
        PUBLIC ENABLE_RENDERER3DS_VULKAN
        PRIVATE $<$<BOOL:${THREE_DS_RECOMP_ENABLE_NRI}>:ENABLE_RENDERER3DS_NRI>)
    target_link_libraries(renderer_3ds_nri_pica_execution
        PUBLIC Vulkan::Vulkan PRIVATE ThreeDsRecomp::RendererExtensionCore)
    if(THREE_DS_RECOMP_ENABLE_NRI)
        target_link_libraries(renderer_3ds_nri_pica_execution PRIVATE NRI)
    endif()
    if(MSVC)
        target_compile_definitions(renderer_3ds_nri_pica_execution
            PRIVATE NOMINMAX)
        target_compile_options(renderer_3ds_nri_pica_execution
            PRIVATE /utf-8)
    endif()
    source_group("renderer3ds/nri"
        FILES ${Source_Files__Renderer3dsNriPica})
endif()

#=================== SM3DL renderer modules ===================

if(CMAKE_SYSTEM_NAME STREQUAL "NintendoSwitch" AND NOT THREE_DS_RECOMP_ENABLE_VULKAN)
    # On Switch (deko3d/GL, Vulkan disabled), only compile modules referenced by
    # the Switch runtime rather than desktop Vulkan/NRI/D3D12/GI/post passes.
    set(Source_Files__Sm3dlnderer
        "sm3dl/azahar_pbr_materials.cpp"
        "sm3dl/azahar_texture_pack.cpp"
        "sm3dl/azahar_texture_pack_panel.cpp"
        "sm3dl/directional_shadows.cpp"
        "sm3dl/graphics_capabilities.cpp"
        "sm3dl/graphics_preset_library.cpp"
        "sm3dl/graphics_settings.cpp"
        "sm3dl/graphics_settings_antialiasing_panel.cpp"
        "sm3dl/graphics_settings_display_panel.cpp"
        "sm3dl/graphics_settings_lighting_panel.cpp"
        "sm3dl/graphics_settings_persistence.cpp"
        "sm3dl/graphics_settings_reflection_panel.cpp"
        "sm3dl/graphics_settings_runtime.cpp"
        "sm3dl/graphics_settings_shadows_panel.cpp"
        "sm3dl/graphics_settings_toon_panel.cpp"
        "sm3dl/graphics_settings_window.cpp"
        "sm3dl/grass_async_placement_builder.cpp"
        "sm3dl/grass_draw_memo.cpp"
        "sm3dl/grass_geometry_registry.cpp"
        "sm3dl/grass_interaction_bridge.cpp"
        "sm3dl/grass_overlay_mask.cpp"
        "sm3dl/grass_persistent_placement_cache.cpp"
        "sm3dl/grass_placement_cache.cpp"
        "sm3dl/grass_primitive_topology.cpp"
        "sm3dl/grass_render_telemetry.cpp"
        "sm3dl/grass_scene_bridge.cpp"
        "sm3dl/grass_settings_panel.cpp"
        "sm3dl/grass_shading_environment.cpp"
        "sm3dl/grass_surface_extractor.cpp"
        "sm3dl/grass_texture_rule_editor.cpp"
        "sm3dl/grass_texture_source_cache.cpp"
        "sm3dl/grass_texture_twins.cpp"
        "sm3dl/grass_visibility.cpp"
        "sm3dl/grass_world_placement_cache.cpp"
        "sm3dl/mxao_settings_panel.cpp"
        "sm3dl/pbr_material_editor.cpp"
        "sm3dl/pbr_material_editor_panel.cpp"
        "sm3dl/pica_geometry_registry.cpp"
        "sm3dl/pica_grass_source.cpp"
        "sm3dl/pica_grass_texture_coordinates.cpp"
        "sm3dl/pica_nri_vertex_input.cpp"
        "sm3dl/pica_scene_semantics.cpp"
        "sm3dl/pica_shadow2d.cpp"
        "sm3dl/pica_toon_telemetry.cpp"
        "sm3dl/presentation_settings_transaction.cpp"
        "sm3dl/reflection_material_editor.cpp"
        "sm3dl/reflection_material_profile.cpp"
        "sm3dl/smaa_lookup_data.cpp"
        "sm3dl/spatial_aa.cpp"
        "sm3dl/texture_assignment_model.cpp"
        "sm3dl/texture_catalog_runtime.cpp"
        "sm3dl/texture_catalog_selection.cpp"
        "sm3dl/texture_catalog_viewer.cpp"
        "sm3dl/texture_preview_artifact.cpp"
        "sm3dl/upscaler_contract.cpp"
        "sm3dl/world_debug_lines.cpp"
    )
else()
    file(GLOB Source_Files__Sm3dlnderer CONFIGURE_DEPENDS
        RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "sm3dl/*.cpp")
    list(FILTER Source_Files__Sm3dlnderer EXCLUDE REGEX
        "^sm3dl/(pica_texture_decode|pica_fragment_lighting)\\.cpp$")
    # SPIR-V pack sources are added with their packs (src/CMakeLists.txt).
    list(FILTER Source_Files__Sm3dlnderer EXCLUDE REGEX "^sm3dl/.*_binaries\\.cpp$")
    if(NOT THREE_DS_RECOMP_ENABLE_VULKAN)
        # This translation unit is Vulkan-only and deliberately has no stub
        # implementation.  Keep Vulkan headers out of OpenGL-only ports such as
        # Nintendo Switch.
        list(REMOVE_ITEM Source_Files__Sm3dlnderer
            "sm3dl/pica_nri_pipeline_state.cpp"
            "sm3dl/pica_pipeline_preparation.cpp"
            "sm3dl/pica_builtin_fragment_families.cpp"
            "sm3dl/pica_guide_sampling_barriers.cpp"
            "sm3dl/dlss_module_loader.cpp"
            "sm3dl/nri_ngx_vulkan_requirements.cpp"
            "sm3dl/immerse_module_loader.cpp")
    endif()
endif()
source_group("sm3dl" FILES ${Source_Files__Sm3dlnderer})
target_sources(three_ds_recomp_runtime PRIVATE ${Source_Files__Sm3dlnderer})
